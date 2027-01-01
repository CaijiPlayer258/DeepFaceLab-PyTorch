  /* ---------- 训练页控制按钮：暂停 / 继续 · 立即保存 · 停止 ---------- */
  function trainCtl(path, okMsg) {
    /* 带上当前模型名：后端会核对"这是不是正在训练的那个"，
       避免界面切到别的模型后点暂停，把另一个训练不声不响停掉。 */
    var _m = (window.__lastTrain && window.__lastTrain.name)
          || (window.__cfgModel && window.__cfgModel.name) || "";
    return fetch(path, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: _m })
    })
      .then(function (r) { return r.json().then(function (d) {
        if (!r.ok) throw new Error(d.detail || "请求失败");
        return d;
      }); })
      .then(function (d) {
        if (okMsg) toast(okMsg, String((d && d.msg) || "").slice(0, 80), "success");
        return d;
      })
      .catch(function (e) { toast("操作失败", String((e && e.message) || e).slice(0, 120), "error"); });
  }

  (function bindRunButtons() {
    document.addEventListener("click", function (e) {
      window.__runClick = (window.__runClick || 0) + 1;
      var t = e.target && e.target.closest ? e.target : null;
      window.__runClickId = t && t.id;
      if (!t || !t.id) return;
      if (t.id === "runPause") {
        var paused = t.textContent.trim() === "继续";
        trainCtl(paused ? "/api/train/resume" : "/api/train/pause",
                 paused ? "已继续" : "已暂停");
        t.textContent = paused ? "暂停" : "继续";
      } else if (t.id === "runSave") {
        t.disabled = true;
        var oldTxt = t.textContent;
        t.textContent = "保存中…";
        trainCtl("/api/train/save", "已请求保存").then(function (d) {
          t.textContent = (d && d.ok) ? "已保存" : oldTxt;
          setTimeout(function () { t.disabled = false; t.textContent = oldTxt; }, 2000);
        });
      } else if (t.id === "runStop") {
        /* 用应用自己的弹窗：原生 confirm 在 Electron 里是系统对话框，
           和整站风格完全不搭（而且键盘焦点会丢）。 */
        confirmBox("停止训练？", "会先让训练进程保存再退出，可能要等十几秒。",
          "停止训练", function () {
            t.disabled = true;
            t.textContent = "停止中…";
            trainCtl("/api/train/stop", "训练已停止").then(function () {
              t.disabled = false;
              t.textContent = "停止";
            });
          }, true);
      }
    });
  })();

  /* ---------- 训练中（骨架：数据先用真实模型 + 模拟值） ---------- */
  /* 训练状态：真进程在跑就按它刷新，没跑就显示模型里最后的 iter */
  var TRAIN_POLL = null;
  function _num(n) { return Number(n || 0).toLocaleString("en-US"); }

  /* 训练状态的唯一来源：徽章、圆点、状态条都读它，避免三处各写一套对不上。
     返回 { text, tone }，tone ∈ blue / green / yellow / red / gray */
  function trainState(d) {
    if (!d) return { text: "连接中", tone: "blue" };
    if (!d.running) {
      return d.ok === false ? { text: "训练失败", tone: "red" }
                            : { text: "已停止", tone: "gray" };
    }
    if (d.stopping) return { text: "正在停止", tone: "red" };
    if (d.paused) return { text: "已暂停", tone: "yellow" };
    if (!d.iter_seen) return { text: "加载中", tone: "blue" };
    return { text: "训练中", tone: "green" };
  }

  /* 显存估算（参考值，误差 ±15%）。
     模型部分按 参数×字节 精确算，激活按 128px/batch8 的实测值线性缩放，
     再加上 cuDNN workspace / CUDA context / 碎片这三项测不出来的固定开销。 */
  /* 显存估算（参考值，误差 ±15%）。
     锚定在一个实测点上：liae-ud / ae256 / e64 / d64 / bf16 / batch8 / R128
     真实训练峰值 = 5.7 GB（nvidia-smi 采样）。分成三块：
       静态  1.26 GB（权重+梯度+优化器动量，实测模型 78.6M 参数 × 16B）
       固定  2.5  GB（cuDNN workspace + CUDA context + 分配器碎片，测不出来）
       激活  1.94 GB（随 batch 线性、随分辨率平方）
     参数个数不去公式推算 —— SAEHD 的 conv 栈宽度和 e_dims 不是线性关系，
     硬推会得出 "2M 参数" 这种离谱数字（真实 78.6M）。 */
  /* 显存估算。
     旧公式把「权重/梯度/优化器状态」乘了 (resolution/128)^2 —— 完全错了：
     分辨率不决定参数量（参数量只由 ae/e/d/d_mask 和架构决定），只影响激活。
     结果 512/ae512 的模型被估成 46.7 GB（实际 8.9 GB），吓得不敢建。
     新公式用「参数量推固定开销 + 经验激活项」，用实测值标定：
       512/ae512/e64/d128/bs1/检查点  -> 实际 8.9 GB
       640/ae512/e64/d128/bs1          -> 实际 11.8 GB
       1024/ae256/e128/d128/bs1/单解码 -> 实际 18.0 GB
     误差约 ±30%，比原来的 5 倍偏差强得多。 */
  function vramEstimate(o) {
    var R = Number(o.resolution) || 128;
    var B = Number(o.batch_size) || 1;
    var ae = Number(o.ae_dims) || 256;
    var eD = Number(o.e_dims) || 64;
    var dD = Number(o.d_dims) || 128;
    var ckpt = !!(o.gradient_checkpointing || o.use_gradient_checkpointing);
    var archi = String(o.archi || "");
    var dmD = Number(o.d_mask_dims) || 32;
    var flags = String(o.archi || "df-udt").toLowerCase();
    var hasT = flags.indexOf("t") >= 0, hasD = flags.indexOf("d") >= 0;
    // ★ 分辨率确实影响参数量，而且是通过 inter 的两个 Dense 层**平方级**影响：
    //   out_res   = R / (32 if -t else 16)     ← encoder 展平后的空间尺寸
    //   lowest    = R / (32 if -d else 16)     ← inter 输出的最低分辨率
    //   dense1 = (e_ch*8 * out_res^2) * ae
    //   dense2 = ae * (lowest^2 * ae)
    // 例：1024 且不带 -t 时 out_res=64，dense1 直接到 10.7 亿参数（就是那个 1073.7M 的张量）。
    var e8 = eD * 8;
    var outRes = Math.floor(R / (hasT ? 32 : 16));
    var lowest = Math.floor(R / (hasD ? 32 : 16));
    var interM = (e8 * outRes * outRes * ae + ae
                  + ae * lowest * lowest * ae + lowest * lowest * ae) / 1e6;
    // encoder + 两个 decoder：与分辨率无关（卷积核/通道数固定），只随 e / d / mask 变
    var encM = 15.65 * Math.pow(Math.max(eD, 16) / 64, 2);
    var decM = 2 * (123.9 * Math.pow(Math.max(dD, 16) / 128, 2)
                    + 8.63 * Math.pow(Math.max(dmD, 8) / 32, 1.5));
    var paramsM = interM + encM + decM;
    /* 每个参数占的字节 = 权重 + 梯度 + 优化器状态。**三者都跟精度有关**，
       原来的公式写死 4+4+optB，完全没读 precision —— 于是 fp16/fp8 也按 fp32 估，
       512 的模型在 fp16 下估出 14 GB「放不下」，实际只有 7 GB 出头。

       dtype 推断：新配置有 precision 字符串；老模型只有 use_bf16 布尔，迁移过来。 */
    var prec = String(o.precision || "").toLowerCase();
    if (!prec) prec = o.use_bf16 ? "bf16" : "fp32";
    // 权重：fp32=4 / bf16,fp16=2 / fp8=1
    var wBytes = (prec === "fp8") ? 1 : ((prec === "bf16" || prec === "fp16") ? 2 : 4);
    // 梯度与权重同 dtype（autocast 下反向也是半精度累积，最终落到权重的 dtype 上）
    var gBytes = wBytes;
    // 优化器状态：Lion 只有 m；Adam/AdaBelief 有 m+v，其中 v 恒 fp32，m 可 bf16
    var opt = String(o.optimizer || "adabelief").toLowerCase();
    var optB;
    if (opt === "lion") {
      optB = 4;                                  // 只有 m
    } else if (o.opt_m_bf16) {
      optB = 2 + 4;                              // m=bf16, v=fp32
    } else {
      optB = 4 + 4;                              // m=fp32, v=fp32
    }
    var perParam = wBytes + gBytes + optB;
    // 单解码器支路：dst 解码器不参与前向/反向，梯度与状态只算 src 那半边
    var singleDec = !!(o.pretrain && o.pretrain_single_decoder);
    var fixedGb = paramsM * perParam / 1024 * (singleDec ? 0.72 : 1.0);
    // 激活值同样受精度影响：autocast 半精度下每个元素占 2 字节而非 4。
    // 1.0 是 fp32 的标定基准；半精度按 0.55 缩（不是 0.5，因为还有 fp32 的累加缓冲）。
    var actScale = (wBytes === 4) ? 1.0 : (wBytes === 2 ? 0.55 : 0.45);
    var actGb = 1.0 * Math.pow(R / 512, 2) * Math.max(B, 1)
                    * Math.sqrt(Math.max(ae, 32) / 512) * (ckpt ? 1.0 : 2.2) * actScale;
    var sysGb = 0.9;

    /* VGG16 感知损失（vgg_perceptual_power > 0）：
       - 固定权重只有 prefix20 的 5.28M 参数 × 4B ≈ 21MB；真正吃显存的是激活。
       - 实测（RTX 5070 Laptop，autocast bf16，VGGFeatureExtractor 4 层切片，
         一次同时保留 pred_src/pred_dst 两条反传图）：
           R256 / B1 = 364 MB，B4 = 1384 MB，B8 = 2730 MB
         拟合：0.026 + 0.330 * B * (R/256)^2 GB（bf16；fp32 按 actScale/0.55 放大）。
         注意：VGG 只在 vgg_perceptual_power > 0 时构建；0 时这里必须为 0。 */
    var vggP = Number(o.vgg_perceptual_power) || 0;
    var vggGb = 0;
    if (vggP > 0) {
      var vggScale = actScale / 0.55;   // 0.55 是 bf16 基准
      vggGb = 0.026 + 0.330 * Math.max(B, 1)
              * Math.pow(R / 256, 2) * vggScale;
    }

    /* GAN 判别器（UNetPatchDiscriminator，gan_power != 0 且非 pretrain）：
       - 参数量取决于 gan_patch_size / gan_dims（实测：dims16 时 patch<=10 0.055M、
         <=20 0.234M、<=36 0.947M、>36 3.799M；随 dims/16 平方缩放）。
       - 固定开销：fp32 权重+梯度+Adam(m,v) ≈ 16 B/参数。
       - 激活：autocast bf16 实测 R256/B1/dims16/patch32 约 50MB（两次 D 反传图），
         按 B、R^2、dims/16 缩放，再留 1.5 倍给 D_step + G_step 的判别器前向峰值。
       - pretrain 时模型强制 gan_power=0，不建 D_src，估算也必须跳过。 */
    var ganP = Number(o.gan_power) || 0;
    var isPretrain = (o.pretrain === true || o.pretrain === 1
                      || o.pretrain === "1" || o.pretrain === "true");
    var ganGb = 0;
    if (ganP !== 0 && !isPretrain) {
      var gPatch = Number(o.gan_patch_size) || Math.max(8, Math.round(R / 8));
      var gDims = Math.max(Number(o.gan_dims) || 16, 8);
      var dimScale = gDims / 16;
      var gParamsM = (gPatch <= 10 ? 0.055154
                    : gPatch <= 20 ? 0.233650
                    : gPatch <= 36 ? 0.946994 : 3.799090)
                     * dimScale * dimScale;
      var gPatchAct = gPatch <= 10 ? 0.95 : (gPatch <= 20 ? 1.2 : (gPatch <= 36 ? 1.1 : 1.35));
      var gFixedGb = gParamsM * 16 / 1024;
      var gActGb = 0.050 * Math.max(B, 1) * Math.pow(R / 256, 2)
                   * dimScale * gPatchAct * 1.5;
      ganGb = gFixedGb + gActGb;
    }

    var total = fixedGb + actGb + sysGb + vggGb + ganGb;
    return { total: total, act: actGb, stat: fixedGb + sysGb,
             vgg: vggGb, gan: ganGb, base: fixedGb + actGb + sysGb };
  }
  window.vramEstimate = vramEstimate;

  /* 显卡总量来自现成的 /api/gpu（routes_models.py）。只取一次，缓存在 window。 */
  function loadGpuInfo(cb) {
    if (window.GPU_INFO) { cb(window.GPU_INFO); return; }
    fetch("/api/gpu").then(function (r) { return r.json(); }).then(function (d) {
      var g = (d && d.gpus && d.gpus[0]) || null;
      window.GPU_INFO = g;
      cb(g);
    }).catch(function () { window.GPU_INFO = null; cb(null); });
  }
  window.loadGpuInfo = loadGpuInfo;

  /* 从参数页读当前值：键名是 data-cfg（和 collectCfgPatch 同一套），
     值可能是 input / select / .sw（开关）/ .seg（分段）四种形态。 */
  window.CFG_VALS = function () {
    var out = {};
    var box = document.getElementById("cfgBox");
    if (!box) return out;
    box.querySelectorAll("[data-cfg]").forEach(function (el) {
      var k = el.dataset.cfg;
      if (!k) return;
      if (el.tagName === "INPUT") out[k] = el.value;
      else if (el.tagName === "SELECT") out[k] = el.value;
      else if (el.classList.contains("sw")) out[k] = el.classList.contains("on");
      else if (el.classList.contains("seg")) {
        var on = el.querySelector("b.on");
        if (on) out[k] = (on.dataset.v !== undefined ? on.dataset.v : on.textContent.trim());
      }
    });
    return out;
  };

  function paintVram() {
    var box = document.getElementById("cfgVram");
    if (!box) return;
    var o = (window.CFG_VALS && window.CFG_VALS()) || {};

    /* ★ 模型参数没读回来之前不要估 —— 显示骨架条。

       以前这里无条件算：go() 切页后 0ms 就调了一次，那时 /config 还没回来，
       控件是空的，resolution/ae_dims 用默认值、precision 回落 fp32，
       算出一个 14 GB 的结论挂在「放不下，请降低分辨率或批次」上，
       而模型真实只需要 4 GB。一个错误的数字比一个明确的「还在算」有害得多：
       用户会真的去降分辨率或砍批次。

       就绪判定看三个关键输入有没有拿到。新建模型时 __cfgOpts 是 null，
       但结构卡里的 resolution/ae 是现成的，所以不能只靠 __cfgOpts。 */
    /* ★ 先补齐结构参数，再做就绪判定 —— 顺序错了等于白judge。

       参数页没有 resolution / ae_dims / e_dims / d_dims / d_mask_dims 这些控件
       （都是建模型时定死的），CFG_VALS() 读不到，必须从 __cfgModel 补。
       以前这段兜底写在判定**后面**，于是判定时 o.resolution 恒为 undefined，
       _ready 永远 false，骨架永久挂着 —— 用户看到「已读入 48 项真实参数」
       却还在「正在读取模型参数…」。 */
    var m = window.__cfgModel || {};
    if (!o.resolution) o.resolution = m.resolution || m.res || 0;
    if (!o.ae_dims) o.ae_dims = m.ae_dims || 0;
    if (!o.e_dims) o.e_dims = m.e_dims || 0;
    if (!o.d_dims) o.d_dims = m.d_dims || 0;
    if (!o.d_mask_dims) o.d_mask_dims = m.d_mask_dims || 0;
    if (!o.archi) o.archi = m.archi || "";

    /* 只要分辨率和精度到手就能算，其余公式里本来就有默认值。
       判定宁可松一点 —— 卡太严的代价是骨架永久挂着，那比估值偏一点更糟。 */
    var _hasPrec = !!(o.precision || o.use_bf16 !== undefined || window.__cfgOpts);
    /* _forced 是 3 秒兜底留下的标记：到点之后就算字段还缺也强制算，
       绝不让骨架永久挂在界面上。 */
    var _forced = !!window.__vramSkelForced;
    var _ready = _forced || !!(o.resolution && _hasPrec);
    if (!_ready && !document.getElementById("nmStruct")) {
      box.className = "vram skel";
      /* 把缺了哪一项直接写在骨架旁边 —— 排查时不用打开 devtools，
         看一眼界面就知道是 resolution 没读到还是精度没读到。 */
      var _miss = [];
      if (!o.resolution) _miss.push("resolution");
      if (!_hasPrec) _miss.push("precision");
      box.innerHTML = "<span class=\"skelbar\"></span>"
        + "<span style=\"color:var(--ink-3)\">正在读取模型参数…（缺 "
        + (_miss.join(" / ") || "?") + "）</span>";
      box.title = "模型参数还没读回来，读完会显示估算值";
      /* 兜底：万一 /config 请求失败或超时，绝不把骨架永久挂在界面上。
         3 秒后无论判定如何都用默认值算一遍，并在 title 里注明「有字段缺失」。 */
      if (!window.__vramSkelTimer) {
        window.__vramSkelTimer = setTimeout(function () {
          window.__vramSkelTimer = null;
          window.__vramSkelForced = true;
          if (window.paintVram) window.paintVram();
        }, 3000);
      }
      return;
    }
    if (window.__vramSkelTimer) { clearTimeout(window.__vramSkelTimer); window.__vramSkelTimer = null; }
    var assumed = false;
    if (!o.resolution) { o.resolution = 128; assumed = true; }
    /* ★ 新建模型时，分辨率和 ae 维度在「新建模型 · 结构」卡里，不在 cfgBox 的
       参数行上（那些行没有 data-cfg）。以前这里读不到就退回上一个/第一个模型的
       resolution —— 于是明明要建 256 的模型，底栏却按 384 估出 "22.6 GB 放不下"，
       跟同一行提示"建议 256 / batch 8，约 3.5 GB"自相矛盾，吓得人不敢建。 */
    if (document.getElementById("nmStruct")) {
      var _nr = document.getElementById("nmRes");
      var _na = document.getElementById("nmAe");
      if (_nr && _nr.value) { o.resolution = Number(_nr.value); assumed = false; }
      if (_na && _na.value) { o.ae_dims = Number(_na.value); }
    }
    box.style.display = "";
    var r = vramEstimate(o);
    var gpu = window.GPU_INFO || {};
    if (!window.GPU_INFO) loadGpuInfo(function () { paintVram(); });
    var total = gpu.total_gb || 0;
    var pct = total ? (r.total / total) * 100 : 0;
    box.className = "vram" + (total && r.total > total ? " bad" : (total && pct > 82 ? " warn" : ""));
    box.innerHTML = "预计显存 <b>" + r.total.toFixed(1) + " GB</b>" +
      (total ? " / 显卡 " + total.toFixed(1) + " GB" : "") +
      (total && r.total > total ? " <b style=\"color:var(--bad)\">放不下，请降低分辨率或批次</b>" : "") +
      (assumed ? " <span style=\"color:var(--ink-3)\">按 128px 估</span>" : "") +
      "<span class=\"vh\">估算值（±30%），训练页显示的才是实测占用</span>";
    /* 把实际代进公式的参数挂到 title 上。估算偏差大的时候（比如明明选了 fp16
       却按 fp32 估），第一件事就是确认这串数对不对 —— 以前只能猜。 */
    try {
      box.title = "估算输入：resolution=" + (o.resolution || "?")
        + " ae=" + (o.ae_dims || "?")
        + " e=" + (o.e_dims || "?")
        + " d=" + (o.d_dims || "?")
        + " dm=" + (o.d_mask_dims || "?")
        + " bs=" + (o.batch_size || "?")
        + " precision=" + (o.precision || "?" )
        + " opt_m_bf16=" + (o.opt_m_bf16 ? "on" : "off")
        + " archi=" + (o.archi || "?")
        + " vgg=" + (Number(o.vgg_perceptual_power) || 0)
        + " gan=" + (Number(o.gan_power) || 0)
        + " gan_patch=" + (o.gan_patch_size || "?")
        + " gan_dims=" + (o.gan_dims || "?")
        + " → " + r.total.toFixed(2) + " GB"
        + "（含 VGG +" + (r.vgg || 0).toFixed(2)
        + " / GAN +" + (r.gan || 0).toFixed(2) + "）";
    } catch (e) { /* title 设置失败不影响显示 */ }
  }
  window.paintVram = paintVram;

  /* paintVram 的全局刷新：参数页任何输入/分段切换后重新估算 */
  document.addEventListener("input", function () {
    if (document.getElementById("cfgVram")) window.paintVram();
  }, true);
  document.addEventListener("click", function (e) {
    var t = e.target;
    if (t && t.closest && t.closest("#cfgBox .seg")) setTimeout(function () { window.paintVram(); }, 0);
  }, true);

  window.trainState = trainState;

  /* 训练页的常驻失败横幅。toast 会自己消失，而"要改配置"类的错误必须一直摆着。 */
  function showRunAlert(title, body, actions) {
    var box = document.getElementById("runAlert");
    if (!box) return;
    var t = document.getElementById("runAlertTitle");
    var b = document.getElementById("runAlertBody");
    var a = document.getElementById("runAlertAct");
    if (t) t.textContent = title || "训练已停止";
    if (b) b.textContent = String(body || "").slice(0, 600);
    if (a) {
      a.innerHTML = "";
      (actions || []).forEach(function (it) {
        var btn = document.createElement("button");
        btn.className = "mini";
        btn.textContent = it.label;
        btn.addEventListener("click", it.onClick);
        a.appendChild(btn);
      });
    }
    box.classList.remove("hide");
  }
  window.showRunAlert = showRunAlert;

  function hideRunAlert() {
    var box = document.getElementById("runAlert");
    if (box) box.classList.add("hide");
  }
  window.hideRunAlert = hideRunAlert;
  (function () {
    var x = document.getElementById("runAlertX");
    if (x) x.addEventListener("click", hideRunAlert);
  })();

  function pollTrain(m) {
    /* 调用点有时不给 m（例如「启动成功后 pollTrain()」），那样右侧统计就永远不刷新。
       记住最近一次训练界面用的模型，后续轮询都拿它。 */
    if (m && m.name) window.__runModel = m;
    var rm = (m && m.name) ? m : window.__runModel;
    if (TRAIN_POLL) clearInterval(TRAIN_POLL);

    /* ★ 给训练页的元素装一层「值没变就不写」的保护。
     *
     * 每次轮询会执行 70+ 次 textContent 赋值、4 次 style.width、14 次
     * style.display。这些赋值哪怕写的是同一个字符串，浏览器仍然要让样式
     * 失效、重新计算、再决定要不要重绘 —— 每 2 秒白做一轮。
     *
     * 做法：在元素实例上盖一个 setter，值相同直接 return，连原型上的原生
     * setter 都不碰。只盖 #p-run 下面的元素，别的地方不受影响。
     */
    var _txDesc = Object.getOwnPropertyDescriptor(Node.prototype, "textContent");
    function _guardText(el) {
      if (!el || el.__txG || !_txDesc || !_txDesc.set) return;
      el.__txG = 1;
      Object.defineProperty(el, "textContent", {
        configurable: true,
        get: function () { return _txDesc.get.call(this); },
        set: function (v) {
          var s = (v == null ? "" : String(v));
          if (_txDesc.get.call(this) === s) return;   /* 值没变：不碰 DOM */
          _txDesc.set.call(this, s);
        }
      });
    }
    /* 同样的道理用在 style.width / style.display 上。
     * 这两个是 CSSStyleDeclaration 上的访问器属性，也能在实例上盖一层。
     * 进度条那种宽度每次轮询都写同一个百分比的情况不少。 */
    function _guardStyle(el, prop) {
      if (!el || !el.style) return;
      var key = "__gs_" + prop;
      if (el[key]) return;
      var proto = Object.getPrototypeOf(document.documentElement.style) ||
                  (typeof CSSStyleDeclaration !== "undefined" ? CSSStyleDeclaration.prototype : null);
      if (!proto) return;
      var d = Object.getOwnPropertyDescriptor(proto, prop);
      if (!d || !d.set) return;
      el[key] = 1;
      Object.defineProperty(el.style, prop, {
        configurable: true,
        get: function () { return d.get.call(this); },
        set: function (v) {
          var s = (v == null ? "" : String(v));
          if (d.get.call(this) === s) return;
          d.set.call(this, s);
        }
      });
    }

    function _guardAll() {
      var root = document.getElementById("p-run");
      if (!root || root.__txAll) return;
      root.__txAll = 1;
      var all = root.querySelectorAll("*");
      for (var _i = 0; _i < all.length; _i++) {
        _guardText(all[_i]);
        _guardStyle(all[_i], "width");
        _guardStyle(all[_i], "display");
      }
      _guardText(root);
    }

    function tick() {
      _guardAll();
      fetch("/api/train/status").then(function (r) { return r.json(); }).then(function (d) {
        window.__lastTrain = d;
        /* 模块加载失败的常驻横幅：内容是后端给的 warnings[]（状态，不是一次性事件），
           显隐由 js/loadbanner.js 决定 —— 训练没在跑就不显示。 */
        if (window.LCSLoadBanner) window.LCSLoadBanner.update(d);
        var iterEl = document.getElementById("runIter");
        if (iterEl && d.iter) iterEl.textContent = Number(d.iter).toLocaleString();
        /* 「点训练 → 等进程起来」这段窗口里，后端还会说 running:false。
           这时候不能把徽章改成「已停止」—— 那会让用户以为刚才那下没生效。 */
        var startingIdle = !!(window.__trainStarting
          && (Date.now() - window.__trainStarting) < 20000
          && !d.running && d.ok !== false);
        var state = startingIdle ? { text: "启动中", tone: "blue" } : trainState(d);
        var stage = document.getElementById("runStage");
        if (stage) {
          stage.textContent = state.text;
          stage.className = "tag t-" + state.tone;
        }
        var dot = document.querySelector("#p-run .live");
        var dotCls = "live s-" + state.tone;
        if (dot && dot.className !== dotCls) dot.className = dotCls;
        var pbtn = document.getElementById("runPause");
        if (pbtn) pbtn.textContent = d.paused ? "继续" : "暂停";
        /* 进程崩了只显示"已停止"会让人以为是自己停的，把真实原因打出来 */
        if (!d.running && d.ok === false && d.error) {
          var logEl0 = document.getElementById("runLog");
          if (logEl0) logEl0.textContent = String(d.error).slice(0, 400);
          /* 显存不足这类错误要**主动弹出来**：只写进日志区，用户以为训练正常停了。 */
          var _errTxt = String(d.error);
          /* 常驻横幅：OOM 必须让用户看到"要改什么"，不能只是闪一下。 */
          if (window.showRunAlert) {
            if (_errTxt.indexOf("显存不足") >= 0) {
              window.showRunAlert("显存不足，训练已停止", _errTxt);
            } else if (_errTxt) {
              window.showRunAlert("训练已停止", _errTxt);
            }
          }
          if (_errTxt.indexOf("显存不足") >= 0 && window.__oomToasted !== _errTxt) {
            window.__oomToasted = _errTxt;
            toast("显存不足", _errTxt.split("\n").slice(0, 3).join(" "), "error", 12000);
          }
        }
        if (d.running && window.hideRunAlert) window.hideRunAlert();
        /* 真进度：iter / 速度 / 已跑 / 剩余（后端 /api/train/status 里都算好了） */
        function _hms(sec) {
          sec = Math.max(0, Math.round(sec));
          var h = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60), s = sec % 60;
          return h ? (h + "h " + m + "m") : (m ? (m + "m " + s + "s") : (s + "s"));
        }
        /* __trainStarting：刚点下「训练」的这几秒，模型里的旧迭代数不能拿来充数 */
        var starting = window.__trainStarting && (Date.now() - window.__trainStarting < 600000);
        if (starting && d.running && d.iter_seen) window.__trainStarting = 0;
        if (starting && !d.running && Date.now() - window.__trainStarting > 8000) window.__trainStarting = 0;
        var idleIter = d.iter || (window.__trainStarting ? 0 : ((rm && rm.iter) || 0));
        if ($("runIter")) $("runIter").textContent = Number(idleIter).toLocaleString("en-US");
        if ($("runTarget")) {
          var tg = d.target_iter || (rm && rm.target_iter) || 0;
          $("runTarget").textContent = tg ? Number(tg).toLocaleString("en-US") : "∞";
        }
        if ($("runSpeed")) {
          $("runSpeed").textContent = (!d.running && !window.__trainStarting) ? "—"
            : (d.paused ? "已暂停"
              : ((d.it_s || 0) > 0 ? (Number(d.it_s).toFixed(2) + " it/s") : "测速中…"));
        }
        /* 学习率与两个 loss：训练日志里每轮都带着，直接照抄比另算可信 */
        if ($("stLr")) {
          $("stLr").textContent = d.lr ? Number(d.lr).toExponential(2) : (d.running ? "—" : "未在训练");
        }
        if (d.history && d.history.length) {
          /* 实时曲线：每个轮询（2 秒）重画一次，曲线才会跟着走 */
          var hs = [], hd = [];
          /* 逐项损失在 history 的第 4 列起：
               h[0]=iter  h[1]=src  h[2]=dst  h[3]=gan  h[4]=dssim  h[5]=mse …
             （runctl 的 ITER_RE 把日志行 [#iter][ms][lr][src][dst] 之后的所有 [x]
              依次接到 iter/src/dst 后面，第一个就是 gan）
             老后端只给 3 列，h[4+] 全是 undefined，下面统一补 0 ——
             chartSVG 对全 0 的项会自动跳过，不会画空线。 */
          /* 必须和后端 _loss_parts 的插入顺序**逐字对齐**（Model_pytorch.py 里
             _p(...) / _parts[...] 的书写顺序），错一个就整体错位到后面的列。
             当前后端顺序：dssim mse em mask edge vgg id style masked_gan d_gan g_gan
                           fixed_d_feat fixed_d_feat_dst fixed_d_logit
             最后三项是固定判别器（weights/GAN，权重永不更新）的原始 loss。
             后端 2026-12 加了它们但这里没同步，导致折线图读不到 —— 后端写的列
             比 PKEYS 长时，多出来的会被 silently 忽略。 */
          var PKEYS = ["dssim", "mse", "em", "mask", "edge", "vgg", "id", "style",
                       "masked_gan", "d_gan", "g_gan",
                       "fixed_d_feat", "fixed_d_feat_dst", "fixed_d_logit"];
          var PKBASE = 4;              /* 跳过 iter / src / dst / gan */
          var hp = {};
          PKEYS.forEach(function (k) { hp[k] = []; });
          /* 不要在这里再 hp.d_gan = [] / push(h[3]) —— PKEYS 循环里已经有
             d_gan 这一列（h[13]），再推一次会让它的长度变成 2N，chartSVG 的
             px=(j/(len-1))*W 会把它横向压缩一半、和其他线错位。 */
          d.history.forEach(function (h) {
            hs.push(h[1]); hd.push(h[2]);
            var _gv = h[3];
            for (var i = 0; i < PKEYS.length; i++) {
              var v = h[PKBASE + i];
              hp[PKEYS[i]].push((typeof v === "number" && isFinite(v)) ? v : 0);
            }
          });
          var box = document.getElementById("chartBox");
          var _last = d.history[d.history.length - 1] || [];
          var sig = hs.length + ":" + hs[hs.length - 1] + ":" + hd[hd.length - 1] +
                    ":" + _last.length + ":" + (hp.d_gan[hp.d_gan.length - 1] || 0) +
                    /* 固定D 是独立的度量，d_gan 不变时它也可能在动（判别器冻结、
                       生成器在学），不带进 sig 的话曲线会停在原地不刷新。 */
                    ":" + ((hp.fixed_d_feat && hp.fixed_d_feat[hp.fixed_d_feat.length - 1]) || 0) +
                    ":" + ((hp.fixed_d_logit && hp.fixed_d_logit[hp.fixed_d_logit.length - 1]) || 0);
          /* 曲线跟着轮询（2 秒）重画，不再额外节流。
           *
           * 曾经为了压 GPU 占用把它限到 5 秒 —— 但后来查明真正的元凶是 app.css
           * 里两处 infinite 动画（.live 的 box-shadow 脉冲、.runstat.busy 的
           * transform 缩放），它们让合成器永不休息。那两处改静态之后，光栅化
           * 7800 个顶点的成本可以忽略，没必要再牺牲曲线刷新率。
           */
          if (box && sig !== window.__chartSig) {
            window.__chartSig = sig;
            window.__chartLive = true;
            box.innerHTML = chartSVG({ src: hs, dst: hd, parts: hp });
            var _cfp = document.getElementById("cfParts");
            if (_cfp) _cfp.innerHTML = partsLegendHtml({ parts: hp });
            if ($("chartHint")) $("chartHint").textContent = "最近 " + hs.length + " iter（实时）";
          }
          if ($("chartAvg")) {
            var tail = d.history.slice(-100);
            var sum = 0;
            tail.forEach(function (h) { sum += (h[1] + h[2]) / 2; });
            $("chartAvg").textContent = (sum / tail.length).toFixed(4);
          }
        }
        var sparkSrc = (rm && rm.spark && rm.spark.src) || [];
        var sparkDst = (rm && rm.spark && rm.spark.dst) || [];
        if ($("runLossSrc")) {
          $("runLossSrc").textContent = (d.loss_src != null) ? Number(d.loss_src).toFixed(4)
            : (!d.running && !window.__trainStarting && sparkSrc.length ? Number(sparkSrc[sparkSrc.length - 1]).toFixed(4) : "—");
        }
        if ($("runLossDst")) {
          $("runLossDst").textContent = (d.loss_dst != null) ? Number(d.loss_dst).toFixed(4)
            : (!d.running && !window.__trainStarting && sparkDst.length ? Number(sparkDst[sparkDst.length - 1]).toFixed(4) : "—");
        }
        if ($("runElapsed")) $("runElapsed").textContent = d.elapsed_s ? ("已跑 " + _hms(d.elapsed_s)) : "—";
        /* 有目标才显示剩余时间；没目标时进度行已经是「X / 不限 iter」，
           再写一句「未设目标迭代」就是同一件事说两遍。 */
        var hasTarget = !!(d.target_iter || (rm && rm.target_iter));
        if ($("runEta")) {
          $("runEta").textContent = d.eta_s != null ? ("约 " + _hms(d.eta_s) + " 剩余") : "";
          $("runEta").style.display = (hasTarget || d.eta_s != null) ? "" : "none";
        }
        if ($("runEtaDot")) {
          $("runEtaDot").style.display = (hasTarget || d.eta_s != null) ? "" : "none";
        }

        /* 右侧统计：全按 /api/models/{name}/stats 的真实值填，取不到就显示 — */
        if (rm && rm.name && !window.__statsBusy) {
          window.__statsBusy = true;
          fetch("/api/models/" + encodeURIComponent(rm.name) + "/stats")
            .then(function (r) { return r.json(); }).then(function (s) {
              window.__statsBusy = false;
              if (!s || s.HTTP) return;
              if (s.gpu) {
                if ($("stGpu")) $("stGpu").textContent = "显存 " + s.gpu.used_gb + " / " + s.gpu.total_gb + " GB";
                if ($("stGpuBar")) $("stGpuBar").style.width =
                  Math.min(100, Math.round(100 * s.gpu.used_gb / (s.gpu.total_gb || 1))) + "%";
                if ($("stUtil")) $("stUtil").textContent = (s.gpu.util == null ? "—" : s.gpu.util + "%");
                if ($("stUtilBar")) $("stUtilBar").style.width = (s.gpu.util == null ? 0 : s.gpu.util) + "%";
              }
              if ($("stCpu")) $("stCpu").textContent = (s.cpu_percent == null ? "—" : s.cpu_percent + "%");
              if ($("stCpuBar")) $("stCpuBar").style.width = (s.cpu_percent || 0) + "%";
              if ($("stRam")) {
                $("stRam").textContent = (s.ram_used_gb == null) ? "—"
                  : (s.ram_used_gb + " / " + s.ram_total_gb + " GB · " + Math.round(s.ram_percent) + "%");
              }
              if ($("stRamBar")) $("stRamBar").style.width = (s.ram_percent || 0) + "%";
              if ($("stDisk")) {
                var parts = [];
                if (s.disk_free_gb != null) parts.push("剩 " + s.disk_free_gb + " GB");
                if (s.model_gb != null) parts.push("模型 " + s.model_gb + " GB");
                $("stDisk").textContent = parts.join(" · ") || "—";
              }
              if ($("stSave") && s.last_save_ts) {
                var mins = Math.max(0, Math.round((Date.now() / 1000 - s.last_save_ts) / 60));
                $("stSave").textContent = mins < 1 ? "刚刚" : (mins < 60 ? mins + " 分钟前" : Math.floor(mins / 60) + " 小时前");
              }
              if ($("stNext")) {
                if (!s.backup_interval) {
                  $("stNext").textContent = "关闭";
                } else {
                  /* 倒计时：4.0 是在「距上次备份 >= backup_interval」时备份，
                     所以按真实的上次备份迭代数算，而不是取模猜（重启后锚点会变）。 */
                  var lt2 = window.__lastTrain || {};
                  var curIt = lt2.iter || s.iter || 0;
                  var lastBak = lt2.last_backup_iter || 0;
                  var left = lastBak > 0
                    ? Math.max(0, s.backup_interval - (curIt - lastBak))
                    : (s.backup_interval - (curIt % s.backup_interval));
                  $("stNext").textContent = lastBak > 0
                    ? ("还有 " + _num(left) + " iter")
                    : ("还有 " + _num(left) + " iter（约）");
                }
              }
              if ($("stBak")) {
                $("stBak").textContent = s.has_backup_dir
                  ? (s.backup_count + (s.max_backups ? " / " + s.max_backups : "") + " 份")
                  : (s.max_backups ? "0 / " + s.max_backups + " 份" : "—");
              }
            }).catch(function () { window.__statsBusy = false; });
        }

        /* 状态条只在「徽章说不清」的时候出现：
           加载模型 / 正在保存 / 正在停止 / 训练失败。
           训练中、已暂停、已停止都不显示 —— 徽章已经写着状态，上面那行已经有迭代数。 */
        var act = "", cls = "", sub = "";
        var showStrip = false;
        if (startingIdle) {
          showStrip = true;
          act = "启动中…";
          cls = "busy";
          sub = "4.0 进程正在起来，模型加载要一会儿";
        } else if (!d.running) {
          if (d.ok === false) {
            showStrip = true;
            cls = "bad";
            sub = String(d.error || "").slice(0, 70);
          }
        } else if (d.stopping) {
          showStrip = true; act = "正在停止…"; cls = "busy"; sub = "等它保存完再退出";
        } else if (d.saving) {
          showStrip = true; act = "正在保存…"; cls = "busy"; sub = "下一个迭代后落盘";
        } else if (!d.paused && !d.iter_seen) {
          showStrip = true; cls = "busy";
          var hint = "";
          (d.log || []).slice().reverse().some(function (l) {
            if (!l || l.charAt(0) === "[") return false;
            hint = String(l).replace(/^[\s·]+/, "").slice(0, 34);
            return true;
          });
          // 后端的 stalled：跑了两分钟一条迭代都没出来 = 卡死在初始化，不是「正在加载」。
          // 引擎那边 Trainer 主线程卡在 e.wait()（无 timeout），出错时只打 traceback 不退出，
          // 以前这里会一直显示「加载模型…已等 17m43s」，用户以为还在加载。
          if (d.stalled) {
            act = "卡在加载";
            cls = "warn";
            /* 具体原因已经在上方 Alert 里说了，这里不再复述 —— 截图上一模一样两行字，
               用户第一反应是「重复了」而不是「出问题了」。状态条只留一句指路。 */
            sub = "原因见上方提示";
          } else {
            act = "加载模型…";
            sub = [d.elapsed_s ? ("已等 " + _hms(d.elapsed_s)) : "", hint].filter(Boolean).join(" · ");
          }
        }

        /* 引擎的常驻提示（[notice]，例如预训练结束重置了 inter）：
           复用模块加载横幅那套 .alert.loadbanner（这里挂 info 蓝色变体），
           状态型 —— 训练还在跑就一直挂着，点 × 只在本次挂载内收起。 */
        /* ★ 卡住（d.stalled）也要升成 Alert。
           以前只在图表下方那行小字里说「加载模型…已等 27s · 请检查 dst 人脸集路径」，
           字号和颜色跟普通状态没区别，用户看不见 —— 而这条恰恰是需要人去改配置的。
           现在走同一个 Alert 容器：有 notice 优先显示 notice，没有且卡住了就显示
           卡住的原因。两者都是「需要用户知道」的事，不该埋在状态条里。 */
        var nEl = document.getElementById("trainNotice");
        if (nEl) {
          var nTxt = "";
          var nCls = "info";
          if (d && d.notice) {
            nTxt = String(d.notice);
          } else if (d && d.stalled) {
            nTxt = String(d.stall_hint || "引擎卡在初始化，一条迭代都没出来");
            nCls = "warn";
          }
          if (!nTxt) {
            nEl.classList.add("hide");
            nEl.hidden = true;
          } else if (!window.__trainNoticeDismissed || nCls === "warn") {
            var nBody = document.getElementById("trainNoticeBody");
            if (nBody) nBody.textContent = nTxt;
            /* 标题跟着场景变：卡住时是「卡在加载」，不是泛泛的「训练提示」 */
            var nTtl = document.getElementById("trainNoticeTitle");
            if (nTtl) nTtl.textContent = (nCls === "warn") ? "卡在加载" : "训练提示";
            /* 卡住是「错误级」，不能像 notice 那样允许点 × 永久收起 ——
               否则用户随手关掉就再也不提示了。 */
            nEl.className = "alert loadbanner " + nCls;
            nEl.classList.remove("hide");
            nEl.hidden = false;
          }
        }
        var strip = document.getElementById("runStat");
        if (strip) {
          strip.className = "runstat " + cls;
          strip.style.display = showStrip ? "" : "none";
          var tEl = document.getElementById("runStatText");
          var sEl = document.getElementById("runStatSub");
          if (tEl) { tEl.textContent = act; tEl.style.display = act ? "" : "none"; }
          if (sEl) sEl.textContent = sub;
        }
        /* 第一行迭代出现 = 训练真的开始了：这时候把占位图换成实时预览（每次开训只自动一次） */
        if (d.running && d.iter_seen) {
          if (!window.__pvAutoDone) {
            window.__pvAutoDone = true;
            if (window.pvAutoAfterStart) window.pvAutoAfterStart();
          }
        } else if (!d.running) {
          window.__pvAutoDone = false;   /* 下次开训再自动一次 */
        }
        /* 没在训练也别把定时器清掉：降频到 5 秒继续看。
           否则在别处（或另一个窗口）开训之后，这个页面永远停在「已停止」。 */
        var want = d.running ? 2000 : 5000;
        if (window.__pollEvery !== want) {
          window.__pollEvery = want;
          if (TRAIN_POLL) clearInterval(TRAIN_POLL);
          TRAIN_POLL = setInterval(tick, want);
        }
      }).catch(function () {});
    }
    /* 先立刻打一枪：进页面那两秒不该停在「连接中…」这种中间态上 */
    window.__pollEvery = 2000;
    tick();
    if (TRAIN_POLL) clearInterval(TRAIN_POLL);
    TRAIN_POLL = setInterval(tick, 2000);
  }
  window.pollTrain = pollTrain;

  function startTraining(name) {
    /* ★ 防重入。
     *
     *   这个函数有 3 个调用点（01-dataset 的模型卡、27-tools-remote 的保存并训练、
     *   40-train-extra 的新建模型），而且按钮没有禁用态 —— 同一帧里被调两次、
     *   或者用户连点，就会并发发出多个 POST /api/train/start。
     *
     *   后端那边以前也没堵住：`running` 只在 _train_worker 里第 613 行才置 True，
     *   而 worker 之前还有写 dat / 探测设备 / 扫目录 / 释放显存会话这些活，
     *   实测窗口 2~8 秒。窗口期内每个请求都能通过「已经在训练」的检查，各起一个
     *   训练进程 —— 每个进程再起 32 个 SampleLoader 预取进程，内存直接爆。
     *
     *   现在两边都堵：后端锁内立即抢占（routes.py:train_start），前端这里也挡一层，
     *   同一时间只有一个请求在飞。name 不参与判断 —— 后端本来就是全局单例，
     *   换模型也得先停掉旧的。 */
    if (window.__trainStartInFlight) return window.__trainStartInFlight;
    /* 先把界面切到训练页并打回「启动中」，再发请求：
       /api/train/start 里要释放合成会话、写 dat、探测设备，可能好几秒，
       以前要等它返回才跳转，用户会以为按钮没反应。 */
    try {
      window.__trainStarting = Date.now();
      if (window.go) window.go("run");
      if (window.trainStartingUi) window.trainStartingUi();
    } catch (e) {}
    var _p = fetch("/api/train/start", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: name })
    }).then(function (r) {
      return r.json().then(function (d) {
        if (!r.ok) throw new Error(d.detail || "启动失败");
        return d;
      });
    });
    window.__trainStartInFlight = _p;
    var _clear = function () { window.__trainStartInFlight = null; };
    _p.then(_clear, _clear);
    return _p;
  }
  window.startTraining = startTraining;
  window.openRun = openRun;

  /* ---------- 训练预览：单图 + 手动刷新 ---------- */
  var PV_TABS = ["原图", "遮罩", "输入", "合并"];

  function pvShow(idx) {
    var st = window.__pv || {};
    idx = Math.max(0, Math.min(3, parseInt(idx, 10) || 0));
    st.idx = idx;
    window.__pv = st;
    /* 自定义预览网格（44-train-preview.js）：内部按 key 比较，数据没变就不碰 DOM */
    if (window.__pvGrid && window.__pvGrid.show) window.__pvGrid.show(idx);
    var tabs = document.querySelectorAll("#pvTabs b");
    Array.prototype.forEach.call(tabs, function (b) {
      b.classList.toggle("on", Number(b.dataset.v) === idx);
    });
    var img = document.getElementById("pvImg");
    var empty = document.getElementById("pvEmpty");
    var crop = document.getElementById("pvCrop");
    var src = st.imgs && st.imgs[idx] ? st.imgs[idx] : "";
    if (crop) crop.style.display = "none";
    if (img) {
      if (src) {
        img.src = src;
        img.style.display = "";
        if (empty) empty.style.display = "none";
      } else {
        img.removeAttribute("src");
        img.style.display = "none";
        if (empty) {
          empty.style.display = "";
          empty.textContent = "还没有预览图 —— 训练跑起来后点「刷新」";
        }
      }
    }
    var hint = document.getElementById("prevHint");
    if (hint) {
      var bits = [];
      if (st.imgs && st.imgs[idx]) {
        if (st.iter) bits.push(_num(st.iter) + " iter");
        if (st.at) {
          var sec = Math.max(0, Math.round((Date.now() - st.at) / 1000));
          bits.push(sec < 60 ? (sec + "s 前") : (Math.floor(sec / 60) + "m 前"));
        }
      }
      hint.textContent = bits.join(" · ");
    }
  }
  window.pvShow = pvShow;

  function pvFetch(silent) {
    var btn = document.getElementById("pvRefresh");
    if (btn && !silent) { btn.disabled = true; btn.classList.add("spin"); }
    /* wait=8：后端会一直等到 4.0 真的吐出一张新图（最多 8 秒）。
       不带这个参数只会立刻返回缓存 —— 点刷新像没反应，就是这个原因。
       进页面那次也给 6 秒：训练在跑的话通常一进来就有图，不用先点一下。 */
    return fetch("/api/train/preview?wait=" + (silent ? "6" : "8")).then(function (r) { return r.json(); }).then(function (j) {
      var list = j.previews || [];
      var st = window.__pv || (window.__pv = { imgs: [], labels: [], iter: 0, at: 0, idx: 0 });
      if (list.length) {
        st.imgs = list.map(function (p) { return p.data ? ("data:image/jpeg;base64," + p.data) : ""; });
        st.labels = list.map(function (p) { return p.name || ""; });
        st.at = Date.now();
      }
      st.iter = j.iter || (window.__lastTrain || {}).iter || 0;
      st.fresh = !!j.fresh;
      st.meta = j.labels || st.meta || null;
      pvShow(st.idx || 0);
      if (btn && !silent) { btn.disabled = false; btn.classList.remove("spin"); }
      if (!silent) {
        if (!list.length) toast("预览还没准备好", "4.0 通常几十秒后才有第一张", "info");
        else if (!j.fresh) toast("没拿到新图", "训练那边还没出下一张，稍后再点一次", "info");
      }
      return { n: list.length, fresh: !!j.fresh };
    }).catch(function () {
      if (btn && !silent) { btn.disabled = false; btn.classList.remove("spin"); }
      return { n: 0, fresh: false };
    });
  }
  window.pvFetch = pvFetch;

  /* 开训后自动拉一次预览：4.0 要跑出第一张才会给图，一次可能落空，
     所以最多重试 3 次、每次隔 12 秒。只在「本次开训」自动这一次。 */
  /* 开训后自动等第一张图。
     以前只重试 3 次 × 12 秒（36 秒）就放弃：新模型或刚迁移过来的模型首次启动时，
     前几十秒往往还没有可预览的样本，一旦放弃就得手动点「刷新」，看起来就是「首次永远没有预览」。
     现在放宽到最多 90 秒、每 6 秒一次，拿到图立刻停。 */
  var PV_AUTO_DEADLINE = 90000;
  function pvAutoAfterStart() {
    var started = Date.now();
    (function attempt() {
      pvFetch(true).then(function (r) {
        if (r && r.n) return;
        if (Date.now() - started < PV_AUTO_DEADLINE) setTimeout(attempt, 6000);
      });
    })();
  }
  window.pvAutoAfterStart = pvAutoAfterStart;

  document.addEventListener("click", function (e) {
    var t = e.target;
    if (!t) return;
    if (t.closest && t.closest("#pvRefresh")) { pvFetch(false); return; }
    var tab = t.closest ? t.closest("#pvTabs b") : null;
    if (tab) { pvShow(Number(tab.dataset.v)); }
  });

  /* 点「开始训练」之后立刻把界面打回「加载模型…」：
     4.0 要几十秒才出第一行迭代，这段时间显示旧数字（或「训练中」）都是假的。 */
  function trainStartingUi() {
    window.__trainStarting = Date.now();
    window.__pvAutoDone = false;
    var dot0 = document.querySelector("#p-run .live");
    if (dot0) dot0.className = "live s-blue";
    if ($("runStat")) {
      $("runStat").className = "runstat busy";
      if ($("runStatText")) $("runStatText").textContent = "启动中…";
      if ($("runStatSub")) $("runStatSub").textContent = "";
    }
    if ($("runStage")) {
      $("runStage").textContent = "启动中";
      $("runStage").className = "tag t-blue";
    }
    if ($("runIter")) $("runIter").textContent = "0";
    if ($("runTarget")) $("runTarget").textContent = "∞";
    if ($("runSpeed")) $("runSpeed").textContent = "测速中…";
    if ($("runElapsed")) $("runElapsed").textContent = "—";
    if ($("runEta")) { $("runEta").textContent = ""; $("runEta").style.display = "none"; }
    if ($("runEtaDot")) $("runEtaDot").style.display = "none";
    if ($("runLossSrc")) $("runLossSrc").textContent = "—";
    if ($("runLossDst")) $("runLossDst").textContent = "—";
    window.__lastTrain = null;
  }
  window.trainStartingUi = trainStartingUi;

  /* 与 4.0 的 _HOT_KEYS 对齐：训练中改这些会立即生效 */
  var HOT_KEYS = {
    crash_threshold: 1, backup_interval: 1, max_backups: 1,
    face_style_power: 1, bg_style_power: 1,
    masked_training: 1, blur_out_mask: 1, eyes_mouth_prio: 1, uniform_yaw: 1,
    lr: 1, lr_cos: 1, lr_total_steps: 1, lr_warmup_steps: 1,
    lr_plateau_factor: 1, lr_plateau_patience: 1, lr_plateau_min_ratio: 1,
    random_src_flip: 1, random_dst_flip: 1, random_hsv_power: 1,
    random_warp: 1, random_occlusion: 1, random_noise: 1,
    random_color_power: 1, random_color_alg: 1,
    ct_mode: 1,
    rotation_range: 1, scale_range: 1, t_range: 1,
    eyes_scale: 1, mouth_scale: 1, edge_enhance_power: 1,
    id_loss_power: 1,
    fixed_d_feature_power: 1, fixed_d_logit_power: 1,
    nan_guard: 1, preview_grade_alg: 1,
    target_iter: 1,
    gradient_checkpointing: 1, clipgrad: 1,
    write_train_log: 1, write_preview_history: 1,
    vgg_perceptual_power: 1, gan_power: 1, true_face_power: 1,
    /* 界面这一行叫「目标批次」，换算成真正的 accum_steps 才落盘。
       行上的 data-k 是 target_batch —— 两个都列上，热标记才挂得上去。 */
    accum_steps: 1, target_batch: 1,
    log_code_stats: 1
  };
  window.HOT_KEYS = HOT_KEYS;

  /* 把参数页上改过的值收集成一个 patch（「保存」和「开始训练」共用） */
  window.collectCfgPatch = collectCfgPatch;
  /* 回填真实参数之后，把「初始值」重记一遍：只有和它不同的项才算改过 */
  function syncCfgBaseline() {
    var box = $("cfgBox");
    if (!box) return;
    box.querySelectorAll("[data-cfg]").forEach(function (el) {
      /* 用户已经动过的行**不能**重置基线。
         这个函数被一个 setTimeout(0) 调用（等设备下拉到货后重填一轮），
         如果那轮晚到、而用户已经开始改值，无差别重置就会把用户的改动吸收成
         「原始值」，下一次保存判定成「参数还是原来的值」—— 表现就是
         「第一次能存，第二次怎么改都存不了，必须重开应用」。 */
      if (el.dataset.dirty === "1") return;
      if (el.dataset.missing === "1") {
        /* 模型里没有这个键 → 不记基线；用户真改过（dirty）时 collectCfgPatch 会把它写进去 */
        delete el.dataset.v0;
        return;
      }
      if (el.tagName === "INPUT") el.dataset.v0 = String(el.value);
      else if (el.tagName === "SELECT") el.dataset.v0 = String(el.value);
      else if (el.classList.contains("sw")) el.dataset.v0 = el.classList.contains("on") ? "1" : "0";
      else if (el.classList.contains("seg")) {
        var on = el.querySelector("b.on");
        if (on) el.dataset.v0 = String(on.dataset.v !== undefined ? on.dataset.v : on.textContent.trim());
      }
    });
  }
  window.syncCfgBaseline = syncCfgBaseline;

  /* 保存成功之后把基线**提交**到当前值，并清掉 dirty。
     
     为什么必须有这一步：`v0` 原本只在「回填 dat」时写一次，保存之后不动。于是
     「改 A → 保存 → 再点保存」的第二次，`nowV !== v0` 仍然成立（A 已经是新值，
     v0 还是加载时的旧值），前端又发一次请求；后端拿到的值已经等于 opts，
     `changed` 为空、`count = 0`，按钮显示「参数还是原来的值」。
     更糟的是 `patch` 非空时不会走 `27-tools-remote.js` 那个 `if (!keys.length) return`，
     而 `patch` 只剩这种「假改动」时后端返回 count=0 —— 用户看到的就是
     「热更新几次之后永远说参数没变」，而且保存后也不跳回训练视图。
     
     提交基线之后：v0 = 刚落盘的值，下一次只有真的再改才会进 patch。
     `dirty` 一起清掉 —— 那一位的语义是「用户改过、还没落盘」，保存完就不成立了。 */
  function commitCfgBaseline() {
    var box = $("cfgBox");
    if (!box) return;
    box.querySelectorAll("[data-cfg]").forEach(function (el) {
      delete el.dataset.dirty;
      if (el.tagName === "INPUT") el.dataset.v0 = String(el.value).trim();
      else if (el.tagName === "SELECT") el.dataset.v0 = String(el.value);
      else if (el.classList.contains("sw")) el.dataset.v0 = el.classList.contains("on") ? "1" : "0";
      else if (el.classList.contains("seg")) {
        var on = el.querySelector("b.on");
        if (on) el.dataset.v0 = String(on.dataset.v !== undefined ? on.dataset.v : on.textContent.trim());
      }
    });
  }
  window.commitCfgBaseline = commitCfgBaseline;

  /* 目标批次 → 累积次数：向下取整（不能整除时用警告提示实际等效值） */
  function accumFromTarget(batchSize, target) {
    var b = Math.max(1, Math.floor(Number(batchSize) || 1));
    var t = Math.floor(Number(target) || 0);
    if (t <= b) return 1;
    return Math.max(1, Math.floor(t / b));
  }
  window.accumFromTarget = accumFromTarget;

  /* 目标批次校验：不能整除时用红字说明实际等效批次，而不是拦着不让存 */
  function validateTargetBatch() {
    var box = $("cfgBox");
    if (!box) return;
    var bEl = box.querySelector("[data-cfg=batch_size]");
    var tEl = box.querySelector("[data-cfg=target_batch]");
    if (!bEl || !tEl) return;
    var b = Math.max(1, Math.floor(Number(bEl.value) || 1));
    var t = Math.floor(Number(tEl.value) || 0);
    var row = tEl.closest(".cfgrow");
    var cd = row && row.querySelector(".cd");
    if (!cd) return;
    var base = "想要的等效批次；= 批次大小 × 累积次数。0 = 关闭累积";
    var eff = accumFromTarget(b, t) * b;
    if (t === 0) {
      cd.textContent = base;
      cd.style.color = "";
      return;
    }
    if (t < b) {
      cd.textContent = "目标批次小于批次大小（" + b + "），不会累积；请填 ≥ " + b + " 或直接填 0";
      cd.style.color = "var(--bad)";
      return;
    }
    if (t % b !== 0) {
      cd.textContent = "⚠ " + t + " 不能被 " + b + " 整除：实际会按 " +
                      (eff / b) + " 次累积，等效批次 " + eff + "（不是 " + t + "）";
      cd.style.color = "var(--warn)";
      return;
    }
    cd.textContent = base + "（当前 " + b + " × " + (eff / b) + " = " + eff + "）";
    cd.style.color = "";
  }
  window.validateTargetBatch = validateTargetBatch;


  /* 用户真的动过某一行 → 打 dirty 标记。
     原因：collectCfgPatch 只报"和基线不同"的行，而基线是回填 dat 时设的；
     dat 里没有的键（max_backups / backup_interval / crash_threshold 等）永远没有基线，
     于是用户填了值也会被静默丢掉 —— 这就是"最大备份数填 3 却不生效"的根因。 */
  (function () {
    function mark(e) {
      var t = e.target;
      var el = t && t.closest ? t.closest("[data-cfg]") : null;
      if (!el) return;
      /* ★ 单纯「点进输入框」不算改过：以前 click 也打 dirty。刚进参数页时
         /config 还没回来，点几下输入框就把这些行标成「用户改过」→ 回填完
         syncCfgBaseline 会跳过 dirty 行 → 基线还停在写死的默认值 → 点保存/
         开始训练时 patch 里带着和 dat 一样的值 → 后端算 changed=0 →
         「参数还是原来的值 / 无改动」。只有「点一下就变值」的控件（seg/sw）
         才在 click 时算改。 */
      if (e.type === "click") {
        var isToggle = el.classList.contains("seg") || el.classList.contains("sw") ||
          !!(t.closest && t.closest(".seg, .sw"));
        if (!isToggle) return;
      }
      el.dataset.dirty = "1";
    }
    ["input", "change", "click"].forEach(function (ev) {
      document.addEventListener(ev, mark, true);
    });
  })();

  /* all=true：新建模型时用 —— 此时模型还不存在，没有"基线"可谈，页面上的值就是用户要的。 */
  function collectCfgPatch(all) {
    var box = $("cfgBox");
    var patch = {};
    window.__cfgDropped = [];
    if (!box) return patch;
    /* 现在只有 archi / face_type（+ 模型名 name）是创建后不可改的（和 _CFG_STRUCTURAL、
       routes_models._STRUCTURAL_KEYS 三处必须一致）。
       ★ 2026-12：resolution 与四个维度（e/ae/d/d_mask）已放开 —— 训练启动时自动转换
       （分辨率重采样 inter / 维度走 resize_dims 的 Net2Wider），所以它们能进 patch 了。
       src / dst 是可改的数据集路径（引擎读 options.src/dst）；
       gan_power / true_face_power / face_style_power / models_opt_on_gpu 是每次训练
       都能改的损失权重与放置开关 —— 以前被错列在这里，改了静默丢弃、刷新回默认。 */
    var STRUCT = ["archi", "face_type", "name"];
    box.querySelectorAll("[data-cfg]").forEach(function (el) {
      var k = el.dataset.cfg;
      if (!k || STRUCT.indexOf(k) >= 0 || el.dataset.ro === "1") return;
      if (el.tagName === "INPUT") {
        var v = el.value.trim();
        if (v === "") return;
        var _pv = !isNaN(Number(v)) ? Number(v) : v;
        /* data-mul：界面上填的是「倍数」，dat 里存的是引擎原始权重（比如感知损失
           ×50）。不收回去的话，界面填 1.0 会被当成 1.0 存进 dat，等于关掉该损失。 */
        var _mulC = Number(el.dataset.mul || 1);
        /* 上限兜底：失焦时的钳制能被绕过（直接改 value 再点保存），这里再挡一次。
           身份损失填过头会 mode collapse，感知填过头只是纹理压过像素——两者都该拦。 */
        var _maxC = el.dataset.max != null ? Number(el.dataset.max) : null;
        if (typeof _pv === "number") {
          if (_maxC != null && _pv > _maxC) _pv = _maxC;
          if (_pv < 0) _pv = 0;
          if (_mulC !== 1) _pv = Math.round(_pv * _mulC * 1e6) / 1e6;
        }
        patch[k] = _pv;
      } else if (el.tagName === "SELECT") {
        patch[k] = el.value;
      } else if (el.classList.contains("sw")) {
        patch[k] = el.classList.contains("on");
      } else if (el.classList.contains("seg")) {
        var on = el.querySelector("b.on");
        if (on) {
          var sv = (on.dataset.v !== undefined ? on.dataset.v : on.textContent.trim());
          var mm = /^([0-9.]+)\s*[（(].*[）)]$/.exec(String(sv));
          patch[k] = mm ? mm[1] : sv;
        }
      }
      /* 只报真的改过的：没动过的行不写回、也不热推。
         以前保存会把整页默认值一起推过去，模型里没有的键
         （crash_threshold / max_backups / log_code_stats…）就被写成 UI 默认值。 */
      /* all===true  : 新建模型，全量（含 missing）
         all==="full" : 保存按钮用 —— **不做基线比较**，只推 dat 里本来就有的键。
                        为什么：基线比较只要有任何一处对不上，用户就会看到「改了却
                        报未变化」，而且极难定位。这里干脆不比，让后端拿 opts 自己
                        算 changed —— 后端已经验证过是对的（新值 count=1、同值 count=0）。
                        跳过 missing 是为了不把界面默认值写进模型。 */
      var _cmp = (all === "full") ? (el.dataset.missing === "1") : !all;
      if (Object.prototype.hasOwnProperty.call(patch, k) && _cmp) {
        /* 没有基线 = 这一行不是我们画的（或还没回填完）。以当前值为基线并跳过，
           宁可这一次不报，也不要把界面默认值当成用户的修改写进模型。 */
        if (el.dataset.v0 === undefined) {
          /* 同样是「界面值」的写法，和 syncCfgBaseline / 上面的 nowV 保持一致。 */
          var _v0now = el.classList.contains("sw")
            ? (el.classList.contains("on") ? "1" : "0")
            : (el.tagName === "INPUT" ? el.value.trim() : String(patch[k]));
          if (el.dataset.dirty === "1") {
            /* 用户主动改过：保留这次的值为"用户修改"，并把当前值记成新基线，
               这样同一个键不会每次都重复推送。 */
            el.dataset.v0 = _v0now;
          } else {
            el.dataset.v0 = _v0now;
            delete patch[k];
          }
        } else {
          /* ★ 比较必须和 v0 在**同一个空间**里做。
             v0 由 syncCfgBaseline 写成 String(el.value)，也就是**界面值**；
             而 patch[k] 对带 data-mul 的行已经乘过倍数（感知损失 ×50），
             于是 "0.05" !== "0.001" 永远成立 —— 每次保存都产生一个假改动，
             请求照发，后端发现值没变返回 count=0，按钮就显示「无改动」。
             用户看到的现象是「热更新几次之后永远说参数没变」。
             现在 INPUT 一律拿界面上那个字符串去比，和 v0 同源。 */
          var nowV = el.classList.contains("sw")
            ? (el.classList.contains("on") ? "1" : "0")
            : (el.tagName === "INPUT" ? el.value.trim() : String(patch[k]));
          /* dat 里没有这个键 + 用户动过 → 就算值刚好等于界面默认值也要写进去。
             否则"把最大备份数设成默认的 3"永远存不进模型（这就是用户报的那个 bug）。 */
          var _force = (el.dataset.missing === "1" && el.dataset.dirty === "1");
          if (!_force && nowV === String(el.dataset.v0)) {
            /* 记下「被判成没改」的行，保存无改动时挂到按钮 title 上，方便定位。 */
            try { window.__cfgDropped.push(k + " 当前=" + nowV + " 基线=" + el.dataset.v0); }
            catch (e3) {}
            delete patch[k];
          }
        }
      }
    });
    /* 目标批次存在 → 换算累积次数（引擎只认 accum_steps） */
    if (patch.target_batch !== undefined || patch.batch_size !== undefined) {
      var _cb = $("cfgBox");
      var _bEl = _cb && _cb.querySelector("[data-cfg=batch_size]");
      var _tEl = _cb && _cb.querySelector("[data-cfg=target_batch]");
      var _b2 = patch.batch_size !== undefined ? patch.batch_size : Number((_bEl || {}).value || 1);
      var _t2 = patch.target_batch !== undefined ? patch.target_batch : Number((_tEl || {}).value || 0);
      patch.accum_steps = accumFromTarget(_b2, _t2);
      /* target_batch 只是界面的换算中间量（引擎只认 accum_steps）——不写进 dat，
         否则它每次都会被算进 changed 的 cold 列表，热改目标批次时提示
         「还要重启 target_batch 才生效」。显示靠 fillCfgRows 现算（batch_size×accum_steps）。 */
      delete patch.target_batch;
    }
    return patch;
  }
  window.collectCfgPatch = collectCfgPatch;

  /* 委托监听：批次大小 / 目标批次 改动时立刻校验（页面重绘后也不用重新绑） */
  document.addEventListener("input", function (e) {
    var el = e.target;
    if (!el || !el.dataset || (el.dataset.cfg !== "batch_size" && el.dataset.cfg !== "target_batch")) return;
    validateTargetBatch();
  }, true);
  document.addEventListener("change", function (e) {
    var el = e.target;
    if (!el || !el.dataset || (el.dataset.cfg !== "batch_size" && el.dataset.cfg !== "target_batch")) return;
    validateTargetBatch();
  }, true);
  window.addEventListener("load", function () { setTimeout(validateTargetBatch, 600); });


  function openRun(m) {
    /* 正在看哪个模型的训练页，参数页的目标就跟着谁：
       从顶栏面包屑「参数设置」进去时 go("train-cfg") 拿 __cfgModel 定位模型，
       以前这里不更新 → 面包屑可能打开上一个别的模型的配置页。 */
    if (m && m.name) window.__cfgModel = m;
    /* 进页面先把占位文案清掉：没连上后端时不该显示 "1.82 it/s · 正式训练" 这种假数据 */
    if ($("runSpeed")) $("runSpeed").textContent = "测速中…";
    if ($("runElapsed")) $("runElapsed").textContent = "—";
    if ($("runEta")) { $("runEta").textContent = ""; $("runEta").style.display = "none"; }
    if ($("runEtaDot")) $("runEtaDot").style.display = "none";
    if ($("runLossSrc")) $("runLossSrc").textContent = "—";
    if ($("runLossDst")) $("runLossDst").textContent = "—";
    if ($("stLr")) $("stLr").textContent = "—";
    /* 已经在训练的话，别把标签重置成「连接中」再等下一次轮询 —— 会闪一下。
       只有确实没在跑时才写成「加载模型…」（从点「训练」到第一枪状态回来的这一瞬）。 */
    var lt = window.__lastTrain;
    var sameRun = !!(lt && lt.running && (!m || !m.name || lt.name === m.name));
    if (!sameRun) {
      if ($("runStage")) {
        $("runStage").textContent = "连接中";
        $("runStage").className = "tag t-blue";
      }
      if ($("runStat")) {
        $("runStat").className = "runstat busy";
        if ($("runStatText")) $("runStatText").textContent = "加载模型…";
        if ($("runStatSub")) $("runStatSub").textContent = "";
      }
      var dot1 = document.querySelector("#p-run .live");
      if (dot1) dot1.className = "live s-blue";
    }
    if (window.pollTrain) window.pollTrain(m);

    var box = $("chartBox");
    var nameEl = $("runName");
    if (nameEl) nameEl.textContent = m ? m.name : "模型";

    /* 预览只放一张，按分类切换；刷新是手动的 —— 自动刷新会打断观察
       （刚看清遮罩边缘，图就被下一轮换掉了）。进入页面时先拉一次，
       之后只有点「刷新」才更新。 */
    /* 不再拿模型里那张 4×5 拼图当占位：没拉到实时图就空着，提示去刷新 */
    window.__pv = { imgs: [], labels: [], iter: 0, at: 0, idx: 0,
                    bs: (m && m.batch_size) || 4, modelIter: (m && m.iter) || 0 };
    /* 没在训练时，运行条读模型里保存的值 —— 显示 0 iter / 一堆破折号看着像没加载出来 */
    if (m && m.iter && !(window.__lastTrain && window.__lastTrain.running)) {
      if ($("runIter")) $("runIter").textContent = _num(m.iter);
      if ($("runTarget")) $("runTarget").textContent = m.target_iter ? _num(m.target_iter) : "∞";
      if ($("runSpeed")) $("runSpeed").textContent = "—";
      var sp = (m.spark && m.spark.src) || [];
      var dp = (m.spark && m.spark.dst) || [];
      if ($("runLossSrc")) $("runLossSrc").textContent = sp.length ? Number(sp[sp.length - 1]).toFixed(4) : "—";
      if ($("runLossDst")) $("runLossDst").textContent = dp.length ? Number(dp[dp.length - 1]).toFixed(4) : "—";
    }
    if ($("prevHint")) {
      $("prevHint").textContent = m && m.batch_size ? ("bs " + m.batch_size) : "—";
    }
    /* 不再拿模型里存的那张 preview.jpg 当占位 —— 它是 4 行 × 5 列的拼图，
       单独摆在预览区里看着像「四张脸拼在一起」。宁可空着，提示去刷新。 */
    pvShow(0);
    if (window.pollTrain) window.pollTrain(m);
    /* 进页面这一次没拿到图，就交给 pvAutoAfterStart 继续等（最多 90 秒）。
       以前这里只请求一次，新模型首次启动正好卡在前几十秒，进来就是一片空白。 */
    pvFetch(true).then(function (r) {
      if (r && r.n) return;
      if (window.pvAutoAfterStart) window.pvAutoAfterStart();
    });

    if (box && !(m && m.spark && m.spark.src && m.spark.src.length)) {
      box.innerHTML = '<div class="chartempty">还没有 loss 记录 —— 跑几十个迭代就有了</div>';
    }
    /* loss 曲线：先用模型里存的历史占位，训练跑起来之后改画实时 history */
    window.__chartLive = false;
    if (box && m && m.spark && m.spark.src && m.spark.src.length) {
      box.innerHTML = chartSVG(m.spark);
      var _cfh = document.getElementById("cfParts");
      if (_cfh) _cfh.innerHTML = partsLegendHtml(m.spark);
      var avg = m.spark.src.slice(-100);
      var mean = avg.reduce(function (a, b) { return a + b; }, 0) / (avg.length || 1);
      if ($("chartAvg")) $("chartAvg").textContent = mean.toFixed(4);
      if ($("chartHint")) $("chartHint").textContent = "最近 " + m.spark.src.length + " iter（模型里存的）";
    }
    go("run");
  }

  /* 安全版 min/max：`Math.min.apply(null, arr)` 在元素上万时会抛
     RangeError: Maximum call stack size exceeded —— 参数是逐个压栈传的。
     训练 history 长起来之后曲线整个不画，表现为「界面卡死」。这里用一次遍历代替。 */
  function _minMax(arr) {
    var lo = Infinity, hi = -Infinity;
    for (var i = 0; i < arr.length; i++) {
      var v = arr[i];
      if (typeof v !== "number" || !isFinite(v)) continue;
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    if (lo === Infinity) { lo = 0; hi = 1; }
    return [lo, hi];
  }

  function chartSVG(spark) {
    var s = (spark && spark.src) || [], d = (spark && spark.dst) || [];
    var pz = (spark && spark.parts) || {};
    /* 后端的 _spark() 把 gan 放在**顶层**（{src,dst,gan,parts}），不在 parts 里。
       这里并进来，让 chartSVG / partsLegendHtml 只需要认识 parts 一种结构 ——
       否则静态刷新那条路上 gan 永远不显示。 */
    if (spark && spark.gan && !pz.gan) {
      pz = Object.assign({}, pz, { gan: spark.gan });
    }
    if (!s.length && !d.length) return "";

    /* ★★ 抽稀到「画布宽度」级别。
     *
     * 画布只有 W=600 像素宽，而后端 _spark() 给 2500 个点 —— 每个像素上堆了
     * 4 个点。更糟的是这张图一次要画 6 条主线（src/dst 各两版：原始 + 平滑）
     * 外加最多 11 条分量线，合计约 37,500 个 SVG 顶点，每 2 秒整体重建一次。
     *
     * 实测（GPU Engine 计数器）：
     *     训练页标签页开着   → GPU 3D 引擎占用 91.5%，训练步时 269 → 572 ms
     *     关掉那个标签页     → GPU 3D 引擎占用  8.2%
     * 也就是说一个折线图把显卡抢走了九成 —— 这不是「画得慢」，是几万个矢量
     * 顶点的光栅化把训练要用的算力吃掉了。
     *
     * 抽稀到 600 点（= 1 点/像素）后形状肉眼无差别，顶点数降到 1/4 以下。
     */
    var _VW = 600;
    function _thin(arr) {
      if (!arr || arr.length <= _VW) return arr;
      var step = arr.length / _VW, out = new Array(_VW);
      for (var _i = 0; _i < _VW; _i++) out[_i] = arr[Math.floor(_i * step)];
      out[_VW - 1] = arr[arr.length - 1];   /* 保最后一个，曲线尾部才对得上 */
      return out;
    }
    s = _thin(s);
    d = _thin(d);
    if (pz) {
      var _pz2 = {};
      for (var _k in pz) _pz2[_k] = _thin(pz[_k]);
      pz = _pz2;
    }

    /* ★ 纵轴只由 src / dst 决定，分量线一律不参与。
     *
     * 以前把所有分量（vgg / id / d_gan / g_gan）并进 all 一起求 min/max。后果：
     * GAN 一旦失衡（判别器直流跑到几千），纵轴被它单方面撑开，src/dst 那两条
     * 0.1~0.5 的曲线被压进底部 2% 的高度里，整张图看起来是「平的」—— 信息全丢了。
     *
     * 现在：比例尺只认 src/dst（用户真正关心的两条），分量线超出范围就**贴顶画**
     * （见 pts/partLines 里的 y < 0 clamp）。这样一条爆掉的曲线不会毁掉整张图，
     * 它自己的形状仍然可读（一条贴着顶边的线本身就是「它超了」的信号）。
     */
    var _mm = _minMax(s.concat(d)), min = _mm[0], max = _mm[1];
    var span = (max - min) || 1;
    var W = 600, H = 160;

    function pts(arr, smooth) {
      var out = [];
      var src = smooth ? movingAvg(arr, 8) : arr;
      for (var i = 0; i < src.length; i++) {
        var x = (i / (src.length - 1 || 1)) * W;
        var y = H - ((src[i] - min) / span) * (H - 10) - 5;
        if (y < 0) y = 0;              /* 超出上界：贴顶画，别让它跑到画布外 */
        if (y > H) y = H;              /* 超出下界：贴底 */
        out.push(x.toFixed(1) + "," + y.toFixed(1));
      }
      return out.join(" ");
    }
    /* poly() 已删除：它画的是每条曲线的「原始版」，和 polyS() 的平滑版叠在
     * 一起只是让图变脏、顶点数翻倍。现在每条线只画一条。 */
    function polyS(arr, color) {
      if (!arr || arr.length < 2) return "";
      return '<polyline fill="none" stroke="' + color + '" stroke-width="1.8"' +
        ' vector-effect="non-scaling-stroke" stroke-linejoin="round" stroke-linecap="round" points="' + pts(arr, true) + '"/>';
    }
    /* 三条水平参考线：0% / 50% / 100%，很淡，只用来判断幅度 */
    var grid = "";
    [0.25, 0.5, 0.75].forEach(function (f) {
      var y = (H * f).toFixed(1);
      grid += '<line x1="0" y1="' + y + '" x2="' + W + '" y2="' + y +
        '" stroke="var(--line)" stroke-width="1" vector-effect="non-scaling-stroke"/>';
    });

    /* ---- 逐项损失：直接叠在这一张图里 ----
       量级和 src/dst 差得极多（dssim ~3、mask ~0.02），共用纵轴会把小的压成直线，
       所以每条各自归一化到自己的 min~max，只用来比形状与趋势。
       全 0 的项 = 该损失没开启，不画。 */
    var partLines = "";
    if (typeof PART_META !== "undefined") {
      PART_META.forEach(function (pm) {
        var arr = pz[pm[0]] || [];
        if (arr.length < 2) return;
        var nz = 0;
        for (var i = 0; i < arr.length; i++) if (Math.abs(arr[i]) > 1e-9) nz++;
        if (nz < 2) return;
        /* 和 src/dst 共用同一套 min/span（比例尺只由 src/dst 定，见函数开头）。
           超出范围的贴顶/贴底画 —— 一条贴着顶边的线本身就是「它超了」的信号。 */
        var o = [];
        for (var j = 0; j < arr.length; j++) {
          var px = (j / (arr.length - 1 || 1)) * W;
          var py = H - ((arr[j] - min) / span) * (H - 10) - 5;
          if (py < 0) py = 0;
          if (py > H) py = H;
          o.push(px.toFixed(1) + "," + py.toFixed(1));
        }
        partLines += '<polyline fill="none" stroke="' + pm[1] + '" stroke-width="1.4"' +
          ' opacity=".95" vector-effect="non-scaling-stroke" stroke-linejoin="round"' +
          ' stroke-linecap="round" points="' + o.join(" ") + '"/>';
      });
    }

    /* 每条曲线只画一条（平滑版）。
     *
     * 以前 src/dst 各画两遍：一条半透明的原始折线（opacity .35）+ 一条实心
     * 平滑版叠在上面。两条线讲的是同一件事，视觉上只让图变脏 —— 顶点数还
     * 直接翻倍。现在只留平滑版，图上就是两条干净的线。
     */
    return '<svg viewBox="0 0 ' + W + " " + H + '" preserveAspectRatio="none">' + grid +
      partLines +
      polyS(d, "var(--chart-dst)") +
      polyS(s, "var(--chart-src)") +
      "</svg>";
  }

  /* 分量曲线的图例：写成和 src/dst 完全一样的 <span><i></i>名字 <b>值</b></span>，
     <i> 由 .chartfoot i 那条规则画成 10x2 的横线，所以左边右边看着是一套东西。 */
  function partsLegendHtml(spark) {
    var pz = (spark && spark.parts) || {}, out = "";
    if (spark && spark.gan && !pz.gan) {
      pz = Object.assign({}, pz, { gan: spark.gan });   /* 同 chartSVG：顶层 gan 并进来 */
    }
    PART_META.forEach(function (pm) {
      var arr = pz[pm[0]] || [];
      if (arr.length < 2) return;
      var nz = 0;
      for (var i = 0; i < arr.length; i++) if (Math.abs(arr[i]) > 1e-9) nz++;
      if (nz < 2) return;              /* 该损失没开启 */
      var lv = arr[arr.length - 1];
      var val = (Math.abs(lv) >= 1 ? lv.toFixed(3) : lv.toFixed(5));
      out += '<span><i style="background:' + pm[1] + '"></i>' +
        (PART_LABEL[pm[0]] || pm[0]) + ' <b>' + val + '</b></span>';
    });
    return out;
  }

  /* 逐项损失曲线：dssim / mse / 眼嘴 / 遮罩 / 边缘 / VGG / ID / 风格。
     量级差得极多（dssim ~3、mask ~0.02），共用纵轴会把小的压成直线，
     所以每条各自归一化到自己的 min~max，主看形状与趋势；图例里标当前值。
     全 0 的项 = 该损失没开启，不画、不占地方。 */
  /* 只画这两条：身份损失和感知损失。
     dssim / mse / 遮罩 / 边缘 / 眼嘴 / 风格虽然都记在 parts 里，但它们是
     src_loss 的常规构成，量级稳定、涨了就是重建变差，单独画线只会挤满图表。
     GAN 的判别器 loss 也在这里，和其他分量共用同一套纵轴。 */
  /* ⚠️ 新增损失曲线一律往这个数组里加一行，**不要另起一张图**。
   *
   * 这里踩过两次：加 GAN 时照着原先那段注释（「量级差一个数量级，所以给独立
   * 纵轴」）在图下面另起了一张小图 —— 从来没被要求过，而且反复被要求「和 id
   * loss 一样画在一起」。那段注释和 ganChartSVG 函数已经删干净，别加回来。
   *
   * 规则：
   *   · 所有分量共用同一套纵轴、同一张 SVG、同一行图例（就像 id 这样）
   *   · 量级差异靠上游 clamp / 训练本身处理，不要在前端另画一张图去迁就
   *   · 加一行 [键名, 颜色] 即可，键名要和 spark.parts 里的键一致
   */
  var PART_META = [
    ["vgg", "#e07f9f"], ["id", "#ff6b6b"], ["d_gan", "#f0b45a"], ["g_gan", "#7fd1f0"],
    /* 固定判别器（weights/GAN，权重永不更新）的原始 loss。
       和 d_gan/g_gan 不是一回事：那两个是「在训的判别器」的对抗量，
       这两个是「冻结的判别器」看着 G 输出时的读数 —— 判别器不变，
       所以它们下降纯粹反映生成器在接近那份冻结度量，没有 D 也在学的干扰。
       特征那条是三层特征 L2 的均值（训练里 0.01 量级），对抗那条是裸 BCE。*/
    ["fixed_d_feat", "#a78bfa"], ["fixed_d_logit", "#34d399"]
  ];
  var PART_LABEL = { vgg: "VGG", id: "ID", d_gan: "D_gan", g_gan: "G_gan",
                     fixed_d_feat: "定D特征", fixed_d_logit: "定D对抗" };

  function movingAvg(arr, n) {
    var out = [], sum = 0;
    for (var i = 0; i < arr.length; i++) {
      sum += arr[i];
      if (i >= n) sum -= arr[i - n];
      out.push(sum / Math.min(i + 1, n));
    }
    return out;
  }


/* 蓝色提示条的 × ：只在本次挂载内收起（刷新/重进训练页会重新出现），
   和 loadbanner 的行为保持一致 —— 它是状态，不是一次性提示。 */
(function () {
  function bind() {
    var x = document.getElementById("trainNoticeX");
    if (!x || x.__bound) return;
    x.__bound = true;
    x.addEventListener("click", function () {
      window.__trainNoticeDismissed = true;
      var el = document.getElementById("trainNotice");
      if (el) { el.classList.add("hide"); el.hidden = true; }
    });
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", bind);
  else bind();
})();
