/* ---------- 训练预览（自定义网格 UI）
   5×N 预览格：悬浮显示文件名（原图列）/ loss（pred 列）· 右键菜单（排除 / 恢复 /
   复制图像 / 复制文件名 / 点文件名打开文件夹定位）· 左键放大查看（滚轮缩放，
   100% = 原图一格实际像素）· 右上角复制预览大图（带冷却与动画）· 底部 toast
   · 窗口分辨率提示 · 只有预览数据真的变了才更新 DOM（不循环重绘）。 */
(function () {
  "use strict";

  var stage = document.getElementById("pvStage");
  if (!stage) return;
  var doc = document;

  function el(tag, cls, html) {
    var e = doc.createElement(tag);
    if (cls) e.className = cls;
    if (html != null) e.innerHTML = html;
    return e;
  }
  function esc(s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, function (ch) {
      return ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[ch];
    });
  }
  function qs(sel, root) { return (root || doc).querySelector(sel); }

  /* ---------- 列定义（col_spec → 列） ---------- */
  var PVX_COL_STD = [
    { spec: "src",      zh: "src 原图", side: "src", orig: true },
    { spec: "src_loss", zh: "src 重建", side: "src", loss: "src" },
    { spec: "dst",      zh: "dst 原图", side: "dst", orig: true },
    { spec: "dst_loss", zh: "dst 重建", side: "dst", loss: "dst" },
    { spec: "pred",     zh: "换脸输出", side: "dst" }
  ];
  function pvxCols(spec) {
    if (!Array.isArray(spec) || !spec.length) {
      return PVX_COL_STD.map(function (c) { return { spec: c.spec, zh: c.zh, side: c.side, orig: !!c.orig, loss: c.loss || null }; });
    }
    if (spec.length === 5 && spec[0] === "src" && spec[1] === "src_loss"
        && spec[2] === "dst" && spec[3] === "dst_loss" && spec[4] === "pred") {
      return PVX_COL_STD.map(function (c) { return { spec: c.spec, zh: c.zh, side: c.side, orig: !!c.orig, loss: c.loss || null }; });
    }
    var out = [], dstSeen = false;
    spec.forEach(function (k) {
      if (k === "src") out.push({ spec: k, zh: "src 原图", side: "src", orig: true });
      else if (k === "src_loss") out.push({ spec: k, zh: "src 重建", side: "src", loss: "src" });
      else if (k === "dst") { dstSeen = true; out.push({ spec: k, zh: "dst 原图", side: "dst", orig: true }); }
      else if (k === "dst_loss") out.push({ spec: k, zh: "dst 重建", side: "dst", loss: "dst" });
      else if (k === "pred") out.push({ spec: k, zh: "换脸输出", side: "dst" });
      else if (k === "cast") out.push({ spec: k, zh: "偏色原图", side: dstSeen ? "dst" : "src", orig: true });
      else if (k === "grade") out.push({ spec: k, zh: "调色预览", side: dstSeen ? "dst" : "src" });
      else out.push({ spec: k, zh: k, side: "src" });
    });
    return out;
  }

  function pvxNormMeta(m) {
    m = m || {};
    var spec = Array.isArray(m.col_spec) ? m.col_spec.slice() : null;
    var cols = pvxCols(spec);
    var rows = parseInt(m.n_samples, 10) || 4;
    var src = Array.isArray(m.src_fnames) ? m.src_fnames.slice() : [];
    var dst = Array.isArray(m.dst_fnames) ? m.dst_fnames.slice() : [];
    var sl = Array.isArray(m.src_loss_vec) ? m.src_loss_vec.slice() : [];
    var dl = Array.isArray(m.dst_loss_vec) ? m.dst_loss_vec.slice() : [];
    var avail = Math.max(src.length, dst.length);
    if (avail && rows > avail) rows = avail;
    if (rows < 1) rows = 4;
    return {
      cols: cols,
      colsSig: cols.map(function (c) { return c.spec + ":" + c.side + (c.orig ? ":o" : "") + (c.loss || ""); }).join("|"),
      rows: rows,
      src: src, dst: dst, srcLoss: sl, dstLoss: dl,
      sig: JSON.stringify([spec, rows, src.slice(0, rows), dst.slice(0, rows), sl.slice(0, rows), dl.slice(0, rows)])
    };
  }

  /* ---------- 状态 ---------- */
  var S = {
    idx: 0, key: "", sheet: "", preSheet: "",
    meta: null, cols: [], rows: 0, colsSig: "",
    cells: [], cw: 0, ch: 0,
    excluded: { src: Object.create(null), dst: Object.create(null) },
    menuTarget: null, lastAction: null,
    view: { open: false, s: 1, tx: 0, ty: 0, drag: null, dragMoved: false, indTimer: 0, closeTimer: 0 }
  };

  /* ---------- 预览区 DOM（网格） ---------- */
  var emptyEl = doc.getElementById("pvEmpty");
  stage.innerHTML = "";
  stage.classList.add("pvx-stage");
  var wrap = el("div", "pvx-wrap");
  var colhead = el("div", "pvx-colhead");
  var grid = el("div", "pvx-grid");
  wrap.appendChild(colhead);
  wrap.appendChild(grid);
  stage.appendChild(wrap);
  if (!emptyEl) { emptyEl = el("span", "pvempty", "还没有预览图 —— 训练跑起来后点「刷新」"); emptyEl.id = "pvEmpty"; }
  stage.appendChild(emptyEl);

  /* 吸顶：把预览工具条实际高度写到 --pvhd-h，列标题按这个高度贴在工具条下面 */
  function pvxSyncSticky() {
    try {
      var card = stage.closest ? stage.closest(".rprev") : null;
      var hd = card ? qs(".pvhd", card) : null;
      if (!card || !hd) return;
      var h = Math.ceil(hd.getBoundingClientRect().height || 0);
      if (h > 0) card.style.setProperty("--pvhd-h", h + "px");
    } catch (e) {}
  }
  pvxSyncSticky();
  window.addEventListener("resize", pvxSyncSticky);
  if (window.ResizeObserver) {
    try {
      var _pvhdEl = qs(".pvhd", stage.closest ? stage.closest(".rprev") : doc);
      if (_pvhdEl) new ResizeObserver(pvxSyncSticky).observe(_pvhdEl);
    } catch (e) {}
  }

  /* ---------- 浮层 DOM（菜单 / 查看器 / 缩放比例 / 分辨率 / toast） ---------- */
  var rootEl = el("div", "pvx-root");
  rootEl.innerHTML = [
    '<div class="pvx-menu" id="pvxMenu" hidden role="menu" aria-label="图片操作">',
    '  <div class="pvx-menu-head" id="pvxMenuHead">',
    '    <button class="pvx-menu-file" id="pvxMenuFile" type="button" title="打开文件夹并选中该文件"></button>',
    '  </div>',
    '  <div class="pvx-menu-sep" id="pvxMenuSep"></div>',
    '  <button class="pvx-mi pvx-mi-danger" id="pvxMiDel" role="menuitem">',
    '    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 6h18M8 6V4h8v2M19 6l-1 14H6L5 6M10 11v6M14 11v6"/></svg>',
    '    <span id="pvxMiDelTx">排除此图</span><span class="pvx-mi-k" id="pvxMiDelK">从数据集中删除</span>',
    '  </button>',
    '  <button class="pvx-mi" id="pvxMiCopyImg" role="menuitem">',
    '    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="9" cy="9" r="2"/><path d="m21 15-4.5-4.5L7 20"/></svg>',
    '    <span>复制图像</span><span class="pvx-mi-k" id="pvxMiCopyImgK">256×256</span>',
    '  </button>',
    '  <button class="pvx-mi" id="pvxMiCopyName" role="menuitem">',
    '    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15V6a2 2 0 0 1 2-2h9"/></svg>',
    '    <span>复制文件名</span>',
    '  </button>',
    '</div>',
    '<div class="pvx-viewer" id="pvxViewer" hidden>',
    '  <div class="pvx-vstage" id="pvxVStage">',
    '    <div class="pvx-vtx" id="pvxVTx">',
    '      <div class="pvx-frame" id="pvxVFrame"><div class="pvx-vimg" id="pvxVImg"></div></div>',
    '      <div class="pvx-cmp" id="pvxCmp" hidden>',
    '        <div class="pvx-cmpp" id="pvxCmpA"><span class="pvx-cmptag">增强前</span><div class="pvx-cmpimg" id="pvxCmpImgA"></div></div>',
    '        <div class="pvx-cmpp" id="pvxCmpB"><span class="pvx-cmptag">增强后</span><div class="pvx-cmpimg" id="pvxCmpImgB"></div></div>',
    '        <div class="pvx-cmpp pvx-diffpane" id="pvxCmpC"><span class="pvx-cmptag">差异层</span><div class="pvx-cmpimg loading" id="pvxCmpImgC"></div></div>',
    '      </div>',
    '    </div>',
    '  </div>',
    '  <div class="pvx-vcap" id="pvxVCap"></div>',
    '  <button class="pvx-vx" id="pvxVClose" type="button" title="关闭 (Esc)">✕</button>',
    '</div>',
    '<div class="pvx-zoom" id="pvxZoom">100%</div>',
    '<div class="pvx-res" id="pvxRes"><div class="pvx-res-k">窗口分辨率</div><div class="pvx-res-v" id="pvxResVal">1280x720</div></div>',
    '<div class="pvx-toast" id="pvxToast" hidden><span class="pvx-toast-tx" id="pvxToastTx"></span><button id="pvxToastUndo" type="button">撤销</button></div>'
  ].join("\n");
  doc.body.appendChild(rootEl);

  var menu = doc.getElementById("pvxMenu");
  var menuHead = doc.getElementById("pvxMenuHead");
  var menuSep = doc.getElementById("pvxMenuSep");
  var menuFile = doc.getElementById("pvxMenuFile");
  var miDel = doc.getElementById("pvxMiDel");
  var miDelTx = doc.getElementById("pvxMiDelTx");
  var miDelK = doc.getElementById("pvxMiDelK");
  var miCopyImg = doc.getElementById("pvxMiCopyImg");
  var miCopyImgK = doc.getElementById("pvxMiCopyImgK");
  var miCopyName = doc.getElementById("pvxMiCopyName");
  var viewer = doc.getElementById("pvxViewer");
  var vStage = doc.getElementById("pvxVStage");
  var vTx = doc.getElementById("pvxVTx");
  var vFrame = doc.getElementById("pvxVFrame");
  var vImg = doc.getElementById("pvxVImg");
  var vCmp = doc.getElementById("pvxCmp");
  var cmpA = doc.getElementById("pvxCmpA");
  var cmpB = doc.getElementById("pvxCmpB");
  var cmpImgA = doc.getElementById("pvxCmpImgA");
  var cmpImgB = doc.getElementById("pvxCmpImgB");
  var cmpC = doc.getElementById("pvxCmpC");
  var cmpImgC = doc.getElementById("pvxCmpImgC");
  var vCap = doc.getElementById("pvxVCap");
  var vClose = doc.getElementById("pvxVClose");
  var zoomInd = doc.getElementById("pvxZoom");
  var resInd = doc.getElementById("pvxRes");
  var resVal = doc.getElementById("pvxResVal");
  var toastEl = doc.getElementById("pvxToast");
  var toastTx = doc.getElementById("pvxToastTx");
  var toastUndo = doc.getElementById("pvxToastUndo");

  /* ---------- 网格构建 ---------- */
  function pvxBuild(meta) {
    S.meta = meta;
    S.cols = meta.cols;
    S.rows = meta.rows;
    S.colsSig = meta.colsSig;
    var nCols = meta.cols.length, nRows = meta.rows;
    var tpl = "repeat(" + nCols + ",minmax(0,1fr))";
    colhead.style.gridTemplateColumns = tpl;
    grid.style.gridTemplateColumns = tpl;
    grid.style.setProperty("--pvx-size", (nCols * 100) + "% " + (nRows * 100) + "%");
    colhead.innerHTML = "";
    pvxSyncSticky();
    meta.cols.forEach(function (c) {
      var sp = el("span", "pvx-ch");
      sp.textContent = c.zh;
      colhead.appendChild(sp);
    });
    grid.innerHTML = "";
    S.cells = [];
    for (var r = 0; r < nRows; r++) {
      for (var c = 0; c < nCols; c++) {
        (function (r, c) {
          var def = meta.cols[c];
          var cell = el("div", "pvx-cell");
          cell.tabIndex = 0;
          cell.setAttribute("role", "gridcell");
          cell.dataset.r = r; cell.dataset.c = c; cell.dataset.side = def.side;
          var img = el("div", "pvx-img");
          img.style.backgroundPosition = (nCols > 1 ? (c * 100 / (nCols - 1)) : 0) + "% " +
                                         (nRows > 1 ? (r * 100 / (nRows - 1)) : 0) + "%";
          cell.appendChild(img);
          if (def.loss) {
            cell.appendChild(el("span", "pvx-loss",
              '<i class="pvx-tag ' + def.side + '">' + def.side + '</i><span class="lv">loss <b>—</b></span>'));
          } else if (def.orig) {
            cell.appendChild(el("span", "pvx-fname",
              '<i class="pvx-tag ' + def.side + '">' + def.side + '</i><span class="nm"></span>'));
          }
          cell.appendChild(el("span", "pvx-badge", "已排除"));
          cell.addEventListener("contextmenu", function (ev) {
            ev.preventDefault(); ev.stopPropagation();
            pvxOpenMenu(ev.clientX, ev.clientY, cell);
          });
          cell.addEventListener("click", function () { pvxCloseMenu(); pvxOpenViewer(cell); });
          cell.addEventListener("keydown", function (ev) {
            if (ev.key === "ContextMenu" || (ev.shiftKey && ev.key === "F10")) {
              ev.preventDefault();
              var rc = cell.getBoundingClientRect();
              pvxOpenMenu(rc.left + rc.width / 2, rc.top + rc.height / 2, cell);
            }
          });
          grid.appendChild(cell);
          S.cells.push(cell);
        })(r, c);
      }
    }
  }

  function pvxPaintCells() {
    var meta = S.meta;
    if (!meta) return;
    for (var i = 0; i < S.cells.length; i++) {
      var cell = S.cells[i];
      var r = +cell.dataset.r, c = +cell.dataset.c, def = S.cols[c];
      if (!def) continue;
      var file = (def.side === "src" ? meta.src[r] : meta.dst[r]) || "";
      if (cell.dataset.file !== file) cell.dataset.file = file;
      var nm = qs(".pvx-fname .nm", cell);
      if (nm && nm.textContent !== file) nm.textContent = file;
      var lb = qs(".pvx-loss .lv b", cell);
      if (lb) {
        var arr = def.loss === "src" ? meta.srcLoss : meta.dstLoss;
        var v = arr && arr[r];
        var txt = (v == null || isNaN(Number(v))) ? "—" : Number(v).toFixed(4);
        if (lb.textContent !== txt) lb.textContent = txt;
      }
      var ex = !!(file && S.excluded[def.side][file]);
      if (cell.classList.contains("excluded") !== ex) cell.classList.toggle("excluded", ex);
      cell.setAttribute("aria-label", (def.zh || "") + (def.orig && file ? (" · " + file) : ""));
    }
  }

  /* 只有预览数据变了才更新（key 比较；没变化直接 return false，不碰 DOM） */
  function pvxApply(idx, force) {
    var st = window.__pv || {};
    var imgs = st.imgs || [];
    var src = imgs[idx] || "";
    var labels = st.labels || [];
    var preIdx = -1;
    for (var _li = 0; _li < labels.length; _li++) {
      if (labels[_li] === "增强前") { preIdx = _li; break; }
    }
    var pre = (preIdx >= 0 && imgs[preIdx]) ? imgs[preIdx] : "";
    var meta = pvxNormMeta(st.meta);
    var key = [idx, st.iter || 0, src.length, src.slice(0, 64), src.slice(-32),
               pre.length, pre.slice(0, 32), meta.sig].join("|");
    if (!force && key === S.key) return false;
    S.key = key; S.idx = idx; S.preSheet = pre;
    var needBuild = !S.meta || S.colsSig !== meta.colsSig || S.rows !== meta.rows;
    if (needBuild) pvxBuild(meta);
    else S.meta = meta;
    if (src !== S.sheet || needBuild) {
      S.sheet = src;
      /* ★ 直接写每个格子的 backgroundImage（内联 style），不再走 CSS 变量：
         640 分辨率下整张预览 sheet 的 data URL ≈ 2.2M 字符，超过 Blink 对
         CSS 自定义属性值的上限 → var(--pvx-sheet) 解析失败，格子全是黑的；
         style.backgroundImage 直写没有这个限制（放大查看器也是直写，所以
         出现「点开能看、不点看不见」）。512 时 sheet 较短，碰巧没超限。 */
      var url = src ? ('url("' + src + '")') : "";
      for (var ci = 0; ci < S.cells.length; ci++) {
        var imEl = qs(".pvx-img", S.cells[ci]);
        if (imEl) imEl.style.backgroundImage = url;
      }
      if (src) {
        var im = new Image();
        im.onload = function () {
          var nc = S.meta && S.meta.cols ? S.meta.cols.length : 5;
          var nr = S.meta ? S.meta.rows : 4;
          S.cw = nc ? Math.round(im.naturalWidth / nc) : im.naturalWidth;
          S.ch = nr ? Math.round(im.naturalHeight / nr) : im.naturalHeight;
          if (S.view.open) pvxViewApply();
        };
        im.src = src;
      }
    }
    pvxPaintCells();
    var has = !!src;
    stage.classList.toggle("pvx-has", has);
    if (emptyEl) {
      emptyEl.style.display = has ? "none" : "";
      if (!has) emptyEl.textContent = "还没有预览图 —— 训练跑起来后点「刷新」";
    }
    return true;
  }

  /* ---------- toast（2.5s，出现/消失都过渡） ---------- */
  var toastTimer = 0, toastHideTimer = 0;
  function pvxToast(html, withUndo) {
    toastTx.innerHTML = html;
    toastUndo.style.display = withUndo ? "" : "none";
    clearTimeout(toastTimer);
    clearTimeout(toastHideTimer);
    toastEl.hidden = false;
    if (!toastEl.classList.contains("show")) {
      void toastEl.offsetWidth;
      toastEl.classList.add("show");
    }
    toastTimer = setTimeout(pvxToastHide, 2500);
  }
  function pvxToastHide() {
    clearTimeout(toastTimer);
    clearTimeout(toastHideTimer);
    if (toastEl.hidden || !toastEl.classList.contains("show")) { toastEl.hidden = true; return; }
    toastEl.classList.remove("show");
    toastHideTimer = setTimeout(function () { toastEl.hidden = true; }, 250);
  }
  toastUndo.addEventListener("click", function () {
    var a = S.lastAction;
    S.lastAction = null;
    pvxToastHide();
    if (a) pvxDoRestore(a.side, a.file, true);
  });

  /* ---------- 后端接口（同源没有就退到 sidecar 8763） ---------- */
  var PVX_SIDECAR = "http://127.0.0.1:8763";
  function pvxModel() {
    return (window.__lastTrain && window.__lastTrain.name)
        || (window.__cfgModel && window.__cfgModel.name) || "";
  }
  function pvxPostAbs(url, body) {
    return fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body || {})
    }).then(function (r) {
      return r.json().catch(function () { return {}; }).then(function (d) {
        if (!r.ok) throw new Error((d && (d.detail || d.message)) || ("HTTP " + r.status));
        return d;
      });
    });
  }
  function pvxOps(name, body) {
    var path = "/api/train/preview/" + name;
    return pvxPostAbs(path, body).catch(function (e) {
      var msg = String((e && e.message) || e);
      if (!/404|405|Not Found|Method Not Allowed|Failed to fetch/i.test(msg)) throw e;
      return pvxPostAbs(PVX_SIDECAR + path, body);
    });
  }

  /* ---------- 排除 / 恢复 / 定位文件 ---------- */
  function pvxDoExclude(side, file) {
    pvxOps("exclude", { name: pvxModel(), side: side, file: file }).then(function () {
      S.excluded[side][file] = true;
      S.lastAction = { side: side, file: file };
      pvxPaintCells();
      pvxToast("已排除 " + side + " · " + esc(file), true);
    }).catch(function (e) {
      pvxToast("排除失败 · " + esc((e && e.message) || e), false);
    });
  }
  function pvxDoRestore(side, file, quiet) {
    return pvxOps("restore", { name: pvxModel(), side: side, file: file }).then(function () {
      delete S.excluded[side][file];
      pvxPaintCells();
      if (!quiet) pvxToast("已恢复 " + side + " · " + esc(file), false);
      return true;
    }).catch(function (e) {
      pvxToast("恢复失败 · " + esc((e && e.message) || e), false);
      return false;
    });
  }
  function pvxReveal(side, file) {
    pvxOps("reveal", { name: pvxModel(), side: side, file: file }).catch(function (e) {
      pvxToast("打开文件夹失败 · " + esc((e && e.message) || e), false);
    });
  }

  /* ---------- 右键菜单 ---------- */
  function pvxOpenMenu(x, y, cell) {
    var def = S.cols[+cell.dataset.c];
    if (!def) return;
    var side = def.side, file = cell.dataset.file || "";
    var isOrig = !!def.orig && !!file;
    var isEx = isOrig && !!S.excluded[side][file];
    S.menuTarget = { cell: cell, side: side, file: file, orig: isOrig };
    menuHead.hidden = !isOrig;
    menuSep.hidden = !isOrig;
    miDel.hidden = !isOrig;
    miCopyName.hidden = !isOrig;
    if (isOrig) {
      menuFile.innerHTML = '<i class="pvx-tag ' + side + '">' + side + "</i>" +
        '<span class="mf-name">' + esc(file) + "</span>" +
        '<span class="mf-go" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 7a1 1 0 0 1 1-1h5l2 2h9a1 1 0 0 1 1 1v9a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1z"/></svg></span>';
      if (isEx) {
        miDel.className = "pvx-mi pvx-mi-restore";
        miDelTx.textContent = "恢复此图";
        miDelK.textContent = "放回数据集";
      } else {
        miDel.className = "pvx-mi pvx-mi-danger";
        miDelTx.textContent = "排除此图";
        miDelK.textContent = "从数据集中删除";
      }
    }
    miCopyImgK.textContent = (S.cw && S.ch) ? (S.cw + "×" + S.ch) : "—";
    menu.hidden = false;
    var mw = menu.offsetWidth, mh = menu.offsetHeight;
    var vw = window.innerWidth, vh = window.innerHeight;
    menu.style.left = Math.max(8, Math.min(x, vw - mw - 8)) + "px";
    menu.style.top = Math.max(8, Math.min(y, vh - mh - 8)) + "px";
  }
  function pvxCloseMenu() { menu.hidden = true; S.menuTarget = null; }

  menuFile.addEventListener("click", function (ev) {
    ev.stopPropagation();
    if (!S.menuTarget) return;
    var t = S.menuTarget;
    pvxCloseMenu();
    if (t.orig && t.file) pvxReveal(t.side, t.file);
  });
  miDel.addEventListener("click", function (ev) {
    ev.stopPropagation();
    if (!S.menuTarget) return;
    var t = S.menuTarget;
    pvxCloseMenu();
    if (!t.orig || !t.file) return;
    if (S.excluded[t.side][t.file]) pvxDoRestore(t.side, t.file);
    else pvxDoExclude(t.side, t.file);
  });
  miCopyImg.addEventListener("click", function (ev) {
    ev.stopPropagation();
    if (!S.menuTarget) return;
    var cell = S.menuTarget.cell;
    pvxCloseMenu();
    pvxCopyCellImage(cell);
  });
  miCopyName.addEventListener("click", function (ev) {
    ev.stopPropagation();
    if (!S.menuTarget) return;
    var file = S.menuTarget.file;
    pvxCloseMenu();
    if (!file) return;
    pvxCopyText(file);
    pvxToast("已复制文件名 · " + esc(file), false);
  });

  doc.addEventListener("click", function (ev) {
    if (!menu.hidden && !menu.contains(ev.target)) pvxCloseMenu();
  });
  doc.addEventListener("contextmenu", function (ev) {
    if (!menu.hidden && !menu.contains(ev.target) && !ev.target.closest(".pvx-cell")) {
      ev.preventDefault(); pvxCloseMenu();
    }
  });
  menu.addEventListener("click", function (ev) { ev.stopPropagation(); });
  window.addEventListener("resize", pvxCloseMenu);
  window.addEventListener("scroll", pvxCloseMenu, true);

  /* ---------- 复制（图像 / 预览大图 / 文本） ---------- */
  function pvxDownload(blob, name) {
    try {
      var a = doc.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = name;
      doc.body.appendChild(a); a.click(); a.remove();
      setTimeout(function () { URL.revokeObjectURL(a.href); }, 2000);
    } catch (e) {}
  }
  function pvxCopyBlob(blob, done, fallback) {
    try {
      if (navigator.clipboard && window.ClipboardItem) {
        navigator.clipboard.write([new ClipboardItem({ "image/png": blob })]).then(done, fallback);
      } else fallback();
    } catch (e) { fallback(); }
  }
  function pvxCopyText(t) {
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(t).catch(function () { pvxCopyTextLegacy(t); });
        return;
      }
    } catch (e) {}
    pvxCopyTextLegacy(t);
  }
  function pvxCopyTextLegacy(t) {
    try {
      var ta = doc.createElement("textarea");
      ta.value = t; ta.style.position = "fixed"; ta.style.opacity = "0";
      doc.body.appendChild(ta); ta.select();
      doc.execCommand("copy");
      doc.body.removeChild(ta);
    } catch (e) {}
  }
  function pvxCopyCellImage(cell) {
    var src = S.sheet, meta = S.meta;
    if (!src || !meta) return;
    var def = S.cols[+cell.dataset.c];
    if (!def) return;
    var r = +cell.dataset.r, c = +cell.dataset.c;
    var im = new Image();
    im.onload = function () {
      try {
        var nc = meta.cols.length, nr = meta.rows;
        var cw = Math.round(im.naturalWidth / nc), ch = Math.round(im.naturalHeight / nr);
        var cv = doc.createElement("canvas");
        cv.width = cw; cv.height = ch;
        cv.getContext("2d").drawImage(im, c * cw, r * ch, cw, ch, 0, 0, cw, ch);
        cv.toBlob(function (blob) {
          if (!blob) { pvxToast("图像合成失败", false); return; }
          pvxCopyBlob(blob,
            function () { pvxToast("已复制图像 · " + cw + "×" + ch, false); },
            function () {
              pvxDownload(blob, "preview_" + def.side + "_r" + r + "_c" + c + ".png");
              pvxToast("剪贴板不可用，已下载图像", false);
            });
        }, "image/png");
      } catch (e) { pvxToast("图像合成失败", false); }
    };
    im.onerror = function () { pvxToast("预览图加载失败", false); };
    im.src = src;
  }

  /* ---------- 右上角「复制预览大图」按钮 ---------- */
  var pvCopyBtn = doc.getElementById("pvCopy");
  var pvCopyTx = doc.getElementById("pvCopyTx");
  var copyCool = 0;
  function pvxSetCopy(mode) {
    if (!pvCopyBtn) return;
    pvCopyBtn.classList.toggle("busy", mode === "busy");
    pvCopyBtn.classList.toggle("ok", mode === "ok");
    pvCopyBtn.disabled = (mode !== "idle");
    if (pvCopyTx) pvCopyTx.textContent = mode === "ok" ? "已复制" : "复制";
    pvCopyBtn.title = mode === "busy" ? "正在合成预览大图…" : (mode === "ok" ? "已复制到剪贴板" : "复制当前预览大图");
  }
  function pvxCopyOkCooldown() {
    pvxSetCopy("ok");
    clearTimeout(copyCool);
    copyCool = setTimeout(function () {
      pvxSetCopy("idle");
      if (!pvCopyBtn) return;
      pvCopyBtn.classList.add("restore");
      setTimeout(function () { pvCopyBtn.classList.remove("restore"); }, 340);
    }, 1600);
  }
  function pvxCopySheet() {
    var src = S.sheet;
    if (!src) { pvxToast("还没有预览图", false); pvxSetCopy("idle"); return; }
    var im = new Image();
    im.onload = function () {
      try {
        var cv = doc.createElement("canvas");
        cv.width = im.naturalWidth; cv.height = im.naturalHeight;
        cv.getContext("2d").drawImage(im, 0, 0);
        cv.toBlob(function (blob) {
          if (!blob) { pvxToast("预览合成失败", false); pvxSetCopy("idle"); return; }
          pvxCopyBlob(blob,
            function () { pvxToast("已复制预览大图 · " + cv.width + "×" + cv.height, false); pvxCopyOkCooldown(); },
            function () {
              pvxDownload(blob, "preview_iter" + ((window.__pv && window.__pv.iter) || 0) + ".png");
              pvxToast("剪贴板不可用，已下载预览大图", false);
              pvxCopyOkCooldown();
            });
        }, "image/png");
      } catch (e) { pvxToast("预览合成失败", false); pvxSetCopy("idle"); }
    };
    im.onerror = function () { pvxToast("预览图加载失败", false); pvxSetCopy("idle"); };
    im.src = src;
  }
  if (pvCopyBtn) {
    pvCopyBtn.addEventListener("click", function () {
      if (pvCopyBtn.disabled) return;
      clearTimeout(copyCool);
      pvxSetCopy("busy");
      pvxCopySheet();
    });
  }

  /* ---------- 大图查看器（左键放大 · 滚轮缩放 · 100% = 原图一格像素） ---------- */
  var V_MIN = 0.5, V_MAX = 4;
  function pvxViewApply() {
    vTx.style.transform = "translate(" + S.view.tx.toFixed(2) + "px," + S.view.ty.toFixed(2) +
                          "px) scale(" + S.view.s.toFixed(4) + ")";
  }
  function pvxSetCellBg(elx, sheetUrl, nc, nr, c, r) {
    elx.style.backgroundImage = 'url("' + sheetUrl + '")';
    elx.style.backgroundSize = (nc * 100) + "% " + (nr * 100) + "%";
    elx.style.backgroundPosition = (nc > 1 ? (c * 100 / (nc - 1)) : 0) + "% " +
                                   (nr > 1 ? (r * 100 / (nr - 1)) : 0) + "%";
  }
  /* 差异层：由「增强前 A」+「增强后 B」求一张 RGBA 透明图 F/α，
     满足 A*(1-α) + F*α = B —— 把它叠在 A 上就得到 B（差值 Matte 分解）。
     每像素取满足 F∈[0,1] 所需的最小 α，再统一按全图最大 α 归一化到 1，
     F = A + (B-A)/α；没变化的像素 α=0（透明）。 */
  function pvxFmtDelta(v) {
    var a = Math.abs(v);
    var s = (a < 0.05) ? "0.0" : a.toFixed(1);
    return (v > 0.05 ? "+" : (v < -0.05 ? "-" : "")) + s;
  }
  function pvxBuildDiff(preUrl, postUrl, nc, nr, c, r, cb) {
    var key = [preUrl.length, preUrl.slice(-32), postUrl.slice(-32), nc, nr, c, r, "matte"].join("|");
    var cache = S.view.diffCache || (S.view.diffCache = {});
    if (cache[key]) { cb(null, cache[key]); return; }
    var ip = new Image(), iq = new Image();
    var left = 2, done = false;
    function fail() {
      if (done) return;
      done = true;
      cb(new Error("load"));
    }
    function ready() {
      if (--left > 0) return;
      if (done) return;
      try {
        var w = Math.round(ip.naturalWidth / nc), h = Math.round(ip.naturalHeight / nr);
        var crop = function (img) {
          var cv = doc.createElement("canvas");
          cv.width = w; cv.height = h;
          var cx = cv.getContext("2d", { willReadFrequently: true });
          cx.drawImage(img, c * w, r * h, w, h, 0, 0, w, h);
          return cx.getImageData(0, 0, w, h);
        };
        var A = crop(ip).data, B = crop(iq).data;
        var n = w * h;
        var req = new Float32Array(n);          /* 每像素满足 F∈[0,1] 所需的最小 alpha */
        var sum = [0, 0, 0];
        var maxReq = 0;
        for (var p = 0; p < n; p++) {
          var i = p * 4;
          var mx = 0, rq = 0;
          for (var ch = 0; ch < 3; ch++) {
            var a = A[i + ch] / 255, b = B[i + ch] / 255;
            var d = b - a;
            sum[ch] += d * 255;
            if (Math.abs(d) > mx) mx = Math.abs(d);
            if (d > 0) {
              if (a < 1) rq = Math.max(rq, d / (1 - a));
            } else if (d < 0) {
              if (a > 0) rq = Math.max(rq, (-d) / a);
            }
          }
          if (mx * 255 < 1.5) { req[p] = 0; continue; }   /* ±1.5 死区压 JPEG 噪声 */
          rq = Math.min(1, rq);
          req[p] = rq;
          if (rq > maxReq) maxReq = rq;
        }
        var out = doc.createElement("canvas");
        out.width = w; out.height = h;
        var octx = out.getContext("2d");
        var od = octx.createImageData(w, h);
        var O = od.data;
        var invMax = maxReq > 0 ? (1 / maxReq) : 0;
        for (var p2 = 0; p2 < n; p2++) {
          var i2 = p2 * 4;
          var rq2 = req[p2];
          if (rq2 <= 0) { O[i2] = O[i2 + 1] = O[i2 + 2] = O[i2 + 3] = 0; continue; }
          var al = rq2 * invMax;                 /* >= 所需最小 alpha，且全图最大为 1 */
          if (al > 1) al = 1;
          for (var c2 = 0; c2 < 3; c2++) {
            var av = A[i2 + c2] / 255;
            var dv = (B[i2 + c2] - A[i2 + c2]) / 255;
            var fv = av + dv / al;
            if (fv < 0) fv = 0; else if (fv > 1) fv = 1;
            O[i2 + c2] = Math.round(fv * 255);
          }
          O[i2 + 3] = Math.round(al * 255);
        }
        octx.putImageData(od, 0, 0);
        var info = { url: out.toDataURL("image/png"),
                     mean: [sum[0] / n, sum[1] / n, sum[2] / n] };
        if (Object.keys(cache).length > 16) cache = S.view.diffCache = {};
        cache[key] = info;
        done = true;
        cb(null, info);
      } catch (e) { fail(); }
    }
    ip.onload = ready; iq.onload = ready;
    ip.onerror = fail; iq.onerror = fail;
    ip.src = preUrl; iq.src = postUrl;
  }
  function pvxOpenViewer(cell) {
    var meta = S.meta, src = S.sheet;
    if (!meta || !src) return;
    var def = S.cols[+cell.dataset.c];
    if (!def) return;
    var r = +cell.dataset.r, c = +cell.dataset.c;
    var nc = meta.cols.length, nr = meta.rows;
    var bw = S.cw || 256, bh = S.ch || 256;
    /* -c 分支（detail_enhance）的 pred 列：左键显示「增强前(解码器输出) | 增强后」对比 */
    var isPred = !def.orig && (!!def.loss || def.spec === "pred");
    var cmp = isPred && !!S.preSheet && S.preSheet !== src;
    var seq = (S.view.seq || 0) + 1;
    S.view.seq = seq;
    if (cmp) {
      vFrame.hidden = true;
      vCmp.hidden = false;
      cmpA.style.width = bw + "px";
      cmpA.style.height = bh + "px";
      cmpB.style.width = bw + "px";
      cmpB.style.height = bh + "px";
      cmpC.style.width = bw + "px";
      cmpC.style.height = bh + "px";
      pvxSetCellBg(cmpImgA, S.preSheet, nc, nr, c, r);
      pvxSetCellBg(cmpImgB, src, nc, nr, c, r);
      cmpImgC.style.backgroundImage = "";
      cmpImgC.style.backgroundSize = "100% 100%";
      cmpImgC.style.backgroundPosition = "center";
      cmpImgC.classList.add("loading");
    } else {
      vCmp.hidden = true;
      vFrame.hidden = false;
      vFrame.style.width = bw + "px";
      vFrame.style.height = bh + "px";
      pvxSetCellBg(vImg, src, nc, nr, c, r);
      cmpImgC.classList.remove("loading");
    }
    var side = def.side, file = cell.dataset.file || "";
    var cap = '<i class="pvx-tag ' + side + '">' + side + "</i>";
    if (def.orig) cap += "<span>" + esc(file) + "</span>";
    else if (def.loss) {
      var arr = def.loss === "src" ? meta.srcLoss : meta.dstLoss;
      var v = arr && arr[r];
      cap += '<span class="lv">loss <b>' + ((v == null || isNaN(Number(v))) ? "—" : Number(v).toFixed(4)) + "</b></span>";
    } else cap += "<span>" + esc(def.zh) + "</span>";
    if (cmp) cap += '<span class="pvx-vcap-d" id="pvxVCapD"></span>';
    vCap.innerHTML = cap;
    pvxCloseMenu();
    clearTimeout(S.view.closeTimer);
    viewer.hidden = false;
    S.view.open = true;
    S.view.s = 1; S.view.tx = 0; S.view.ty = 0; S.view.drag = null;
    pvxViewApply();
    requestAnimationFrame(function () { viewer.classList.add("on"); });
    if (cmp) {
      pvxBuildDiff(S.preSheet, src, nc, nr, c, r, function (err, info) {
        if (err || !S.view.open || seq !== S.view.seq) return;
        cmpImgC.classList.remove("loading");
        cmpImgC.style.backgroundImage = 'url("' + info.url + '")';
        var dEl = doc.getElementById("pvxVCapD");
        if (dEl) {
          dEl.textContent = "Δ均值 R" + pvxFmtDelta(info.mean[0]) +
            " G" + pvxFmtDelta(info.mean[1]) + " B" + pvxFmtDelta(info.mean[2]);
        }
      });
    }
  }
  function pvxCloseViewer() {
    if (!S.view.open) return;
    S.view.open = false;
    S.view.seq = (S.view.seq || 0) + 1;
    cmpImgC.classList.remove("loading");
    S.view.drag = null;
    viewer.classList.remove("on");
    zoomInd.classList.remove("on");
    clearTimeout(S.view.indTimer);
    S.view.closeTimer = setTimeout(function () { viewer.hidden = true; }, 180);
  }
  function pvxShowZoomInd() {
    zoomInd.textContent = Math.round(S.view.s * 100) + "%";
    zoomInd.classList.add("on");
    clearTimeout(S.view.indTimer);
    S.view.indTimer = setTimeout(function () { zoomInd.classList.remove("on"); }, 720);
  }
  viewer.addEventListener("wheel", function (ev) {
    if (!S.view.open) return;
    ev.preventDefault();
    var factor = Math.exp(-ev.deltaY * 0.0016);
    var ns = Math.min(V_MAX, Math.max(V_MIN, S.view.s * factor));
    if (Math.abs(ns - S.view.s) > 1e-6) {
      var rc = vStage.getBoundingClientRect();
      var mx = ev.clientX - (rc.left + rc.width / 2);
      var my = ev.clientY - (rc.top + rc.height / 2);
      var k = ns / S.view.s;
      S.view.tx = mx - (mx - S.view.tx) * k;
      S.view.ty = my - (my - S.view.ty) * k;
      S.view.s = ns;
      pvxViewApply();
    }
    pvxShowZoomInd();
  }, { passive: false });
  vStage.addEventListener("mousedown", function (ev) {
    if (!S.view.open || ev.button !== 0) return;
    S.view.drag = { x: ev.clientX, y: ev.clientY, tx: S.view.tx, ty: S.view.ty };
    S.view.dragMoved = false;
    vStage.classList.add("drag");
    ev.preventDefault();
  });
  window.addEventListener("mousemove", function (ev) {
    if (!S.view.drag) return;
    var dx = ev.clientX - S.view.drag.x, dy = ev.clientY - S.view.drag.y;
    if (Math.abs(dx) + Math.abs(dy) > 3) S.view.dragMoved = true;
    S.view.tx = S.view.drag.tx + dx;
    S.view.ty = S.view.drag.ty + dy;
    pvxViewApply();
  });
  window.addEventListener("mouseup", function () {
    if (S.view.drag) { S.view.drag = null; vStage.classList.remove("drag"); }
  });
  vStage.addEventListener("click", function (ev) {
    if (ev.target === vStage && !S.view.dragMoved) pvxCloseViewer();
  });
  vStage.addEventListener("dblclick", function () {
    if (!S.view.open) return;
    S.view.s = 1; S.view.tx = 0; S.view.ty = 0;
    pvxViewApply();
    pvxShowZoomInd();
  });
  vClose.addEventListener("click", function (ev) { ev.stopPropagation(); pvxCloseViewer(); });

  doc.addEventListener("keydown", function (ev) {
    if (ev.key === "Escape") {
      if (S.view.open) { pvxCloseViewer(); return; }
      if (!menu.hidden) pvxCloseMenu();
      pvxToastHide();
    }
  });

  /* ---------- 窗口分辨率提示（底部正中，停手 800ms 后渐隐） ---------- */
  var resTimer = 0;
  function pvxShowRes() {
    resVal.textContent = window.innerWidth + "x" + window.innerHeight;
    resInd.classList.add("on");
    clearTimeout(resTimer);
    resTimer = setTimeout(function () { resInd.classList.remove("on"); }, 800);
  }
  window.addEventListener("resize", pvxShowRes);

  /* ---------- 对外接口 ---------- */
  window.__pvGrid = {
    show: function (idx) { return pvxApply(idx); },
    refresh: function () { return pvxApply((window.__pv && window.__pv.idx) || 0, true); }
  };
  /* 初始状态：还没拉到预览图 → 网格隐藏、空态显示 */
  try {
    pvxApply((window.__pv && window.__pv.idx) || 0);
  } catch (e) {}
})();
