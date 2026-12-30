  /* ---------- 参数设置（照 4.0 training_config_page 的分组） ---------- */
  var CFG_GROUPS = [
    { t: "模型架构参数", note: "创建后不可修改", ro: true, rows: [
      ["模型名称", "name"], ["分辨率", "resolution"], ["archi", "archi"],
      ["e_dims", "e_dims"], ["ae_dims", "ae_dims"], ["d_dims", "d_dims"], ["d_mask_dims", "d_mask_dims"]
    ]},
    { t: "数据集参数", rows: [
      /* 默认值必须指到 aligned 子目录：引擎要的是对齐脸（DFLJPG），不是原始帧。
         以前写的是父目录，而后端只在「路径为空」时才补 aligned —— 非空就直接用，
         于是新建模型默认就是坏的，报「请检查 dst 人脸集路径」。 */
      { k: "src", l: "src 人脸集", t: "path", v: "workspace\\data_src\\aligned" },
      { k: "dst", l: "dst 人脸集", t: "path", v: "workspace\\data_dst\\aligned" },
      { k: "face_type", l: "人脸类型", t: "sel", ro: true, o: ["whole_face", "full_face", "half_face", "midfull_face", "head"], v: "whole_face",
        d: "新建模型时按这一项确定，建完就固定在模型里" }
    ]},
    { t: "训练参数", rows: [
      { k: "batch_size", l: "批次大小", t: "num", v: "8", d: "每次训练的样本数量" },
      { k: "hard_sample_boost", l: "难样本重采样", t: "num", v: "0.25", max: 0.5,
        d: "0 = 关闭。每批最多用这个比例的位置重放 loss 偏高的样本（默认 0.25，上限 0.5）；loss 降回中位数附近就移出" },
      { k: "target_batch", l: "目标批次", t: "num", v: "0",
        d: "想要的等效批次；= 批次大小 × 累积次数。0 = 关闭累积" },
      { k: "target_iter", l: "目标迭代数", t: "num", v: "0", d: "0 表示无限训练" },
      /* 四档精度，存 precision 字符串。老模型没有这个键、只有 use_bf16 时，
         后端会自己迁移（True→bf16 / False→fp32），所以这里换 key 不会丢配置。 */
      { k: "precision", l: "训练精度", t: "seg",
        o: ["fp32", "bf16", "fp16", "fp8"], v: "bf16",
        d: "fp32 最稳最慢 · bf16 几乎不溢出 · fp16 快但有下溢要靠缩放 · fp8 更快但需逐张量缩放" },
      { k: "nan_guard", l: "NaN 保护", t: "sw", v: 0,
        d: "每步扫一遍梯度，命中非有限就丢弃该步。约 4% 开销；fp16/fp8 自动开启" },
      // opt_m_bf16 已移除：实测 m/v 降到 bf16 后和 fp32 的 p/g 混 dtype，
      // 优化器主循环每步都要 cast —— 39M 参数实测 19.36 -> 38.71 ms（慢 2 倍），
      // 省下的显存还不够付转换成本。后端 state_bf16 参数与 bf16 分支保留供复现。
      { k: "gradient_checkpointing", l: "梯度检查点", t: "sw", v: 0, d: "省显存，略慢（实测慢 2.4 倍，慎用）" },
      { k: "clipgrad", l: "梯度裁剪", t: "sw", v: 1, d: "防止梯度爆炸" },
      { k: "models_opt_on_gpu", l: "优化器放显存", t: "sw", v: 1,
        d: "关掉可省显存，但每步要来回搬 m/v（实测慢 24%）" },
      { k: "channels_last", l: "NHWC 访存", t: "sw", v: 0,
        d: "卷积用 channels_last 布局。单层快 1.5 倍，但整模型端到端测不出差别，默认关" },
      { k: "use_fast_generator", l: "快速生成器", t: "sw", v: 0 },
      { k: "write_preview_history", l: "写入预览历史", t: "sw", v: 0, d: "预览图存到 _history" },
      { k: "pretrain", l: "预训练", t: "sw", v: 0, d: "只练通用特征" },
      { k: "pretrain_single_decoder", l: "预训练单解码器", t: "sw", v: 0, d: "预训练时只用一个解码器" },
      { k: "crash_threshold", l: "崩溃阈值", t: "num", v: "0.0", d: "loss 超过它视为崩溃，不覆盖备份" },
      { k: "log_code_stats", l: "Inter code 分布日志", t: "num", v: "0", d: "0 = 关闭，每 N 迭代输出一次" },
      { k: "max_backups", l: "最大备份数", t: "num", v: "3" },
      /* 下面三项引擎一直在读、也一直写在 dat 里，但参数页以前没有对应控件 ——
         用户只能直接改 dat 才能动它们，改前的摘要也不显示，等于隐形参数。 */
      { k: "write_train_log", l: "训练日志 CSV", t: "sw", v: 0,
        d: "在模型目录写 <模型名>_train_log.csv" },
      { k: "eager_mode", l: "即时模式(XLA)", t: "sw", v: 0,
        d: "仅 SAEHD；需要 torch_xla，普通训练保持关闭" }
    ]},
    { t: "优化器参数", rows: [
      { k: "optimizer", l: "优化器", t: "seg", o: ["adam", "adabelief", "lion"], v: "adam" },
      { k: "lr", l: "学习率", t: "num", v: "0.00005" },
      { k: "lr_policy", l: "学习率策略", t: "seg", o: ["None", "CosineAnnealingLR"], v: "None" },
      { k: "lr_cos", l: "余弦周期", t: "num", v: "0", d: "0 = 关闭" },
      { k: "lr_total_steps", l: "学习率总步数", t: "num", v: "0", d: "0 = 关闭" },
      { k: "lr_plateau_factor", l: "平台衰减系数", t: "seg", o: ["1.0", "0.5", "0.7", "0.3"], v: "1.0", d: "1.0 = 关闭" },
      { k: "lr_plateau_patience", l: "平台耐心", t: "num", v: "0", d: "连续 N 轮不降才衰减" },
      { k: "lr_plateau_min_ratio", l: "平台最小比例", t: "num", v: "0.1" },
      { k: "lr_warmup_steps", l: "LR 预热步数", t: "num", v: "0", d: "0 = 关闭；前 N 步线性升温" },
      { k: "pia_cycle_power", l: "PIA 周期", t: "num", v: "1.0" }
    ]},
    { t: "损失", note: "0 = 关闭", rows: [
      /* 前 3 行是重建损失自己的三个旋钮；后 3 行是「三种损失各占多少」的横向对比。
         重建损失没有权重参数（它恒为基准），所以那一行用 t:"info" 做成只读——
         否则用户会以为「感知填 50 就是重建的 50 倍」，而实际 50 只等于 1 倍。 */
      { k: "masked_training", l: "重建损失 · 遮罩内", t: "sw", v: 1,
        d: "Reconstruction Loss（DSSIM + MSE）。只算遮罩区域；关掉算全图。遮罩分支始终在训练" },
      { k: "eyes_mouth_prio", l: "重建损失 · 嘴眼优先", t: "sw", v: 0,
        d: "提高眼睛/嘴部区域的权重；区域大小用「眼睛缩放」「嘴巴范围」调" },
      { k: "edge_enhance_power", l: "重建损失 · 遮罩边界", t: "num", v: "0.0",
        d: "把预测按遮罩贴回原图、再和原图比一次：压住遮罩边缘的接缝。0.0~20.0（原名「边缘增强」，其实和边缘滤波无关）" },
      { k: "_loss_base", t: "info", l: "重建损失", v: "1.00 基准",
        d: "Reconstruction Loss。上面三项的加权和，恒为基准 —— 下面两项填的是相对它的倍数" },
      /* 为什么这里不放"档位按钮 + 数字框"两个控件：一个数只能有一个控件。
         两者并排时，选中的档位和框里的值会各说各话（选了"轻"、框里还是 0），
         用户不知道该信哪个。推荐值写进说明就够了。 */
      /* mul 是「显示 × mul = 存进 dat 的值」的显示层换算：
         感知损失的引擎权重是 power/50，所以界面上填 1.0 就是与重建等权，
         存进 dat 还是老格式的 50 —— 老模型回填时除以 50 显示成 1.0，不会看起来"没动"。 */
      { k: "vgg_perceptual_power", l: "感知损失", t: "num", v: "0.0", mul: 50, max: 2,
        d: "Perceptual Loss（Johnson 2016）。VGG16 特征 L1，按「相对重建损失的倍数」填：1.0 ≈ 等权" },
      { k: "fixed_d_feature_power", l: "固定D 感知损失", t: "num", v: "0.0", max: 10,
        d: "同上，但用 weights/GAN 里那份权重不更新的判别器当特征提取器（LPIPS 式）。" +
          "和 VGG 那条二选一或叠加都行；不吃显存，判别器只在 loss 里跑一次" },
      { k: "id_loss_power", l: "身份损失", t: "num", v: "0.0", max: 1,
        d: "Identity Loss（ArcFace）。同样按倍数；0.15 安全，超过 0.3 前 2000 迭代会塌（实测）" }
    ]},
    { t: "GAN 训练参数", rows: [
      { k: "gan_power", l: "GAN 强度", t: "num", v: "0.0", d: "0 = 关闭 GAN" },
      { k: "gan_patch_size", l: "GAN 块大小", t: "num", v: "32",
        d: "判别器的感受野。改这个会重建判别器——之前的 GAN 进度全部作废，建议新建模型时就定好" },
      { k: "gan_dims", l: "GAN 维度", t: "num", v: "16",
        d: "判别器通道数。同样会重建判别器，改完等于从头训 GAN" },
      { k: "fixed_d_logit_power", l: "固定D 对抗强度", t: "num", v: "0.0",
        d: "对抗冻结的判别器。★会坍缩，只在 0.0005~0.002 下当纹理增强" }
    ]},
    { t: "补丁参数", note: "0 = 关闭", rows: [
      { k: "true_face_power", l: "真脸强度", t: "num", v: "0.0", d: "CodeDiscriminator 真脸损失权重" },
      { k: "face_style_power", l: "面部风格强度", t: "num", v: "0.0", d: "风格迁移中面部的权重" },
      { k: "bg_style_power", l: "背景风格强度", t: "num", v: "0.0", d: "风格迁移中背景的权重" }
    ]},
    { t: "数据增强参数", rows: [
      { k: "rotation_range", l: "旋转范围", t: "num", v: "10" },
      { k: "scale_range", l: "缩放范围", t: "num", v: "0.15" },
      { k: "t_range", l: "偏移范围", t: "num", v: "0.05" },
      { k: "random_warp", l: "随机扭曲", t: "sw", v: 1,
        d: "对输入图像做弹性形变、重建目标不变：让模型在五官被扭曲的情况下也能解码出正常形状的人脸，减少 dst 五官形状对 src 解码结果的影响" },
      { k: "random_hsv_power", l: "随机 HSV 强度", t: "num", v: "0.0",
        d: "0.0~0.3 · 随机调整输入的 HSV：让模型从输入就学习更丰富的色彩，解出的人脸颜色也更丰富" },
      { k: "ct_mode", l: "颜色迁移", t: "sel", o: ["none", "rct", "mt", "lct", "mkl", "mkl-lab", "mkl-m", "idt", "idt-m", "sot", "sot-lab", "sot-m", "hm", "hm-l", "mix", "mix-m", "lut"], v: "none",
        d: "把 src 的颜色映射到 dst 上：通过改变输入数据，让模型学习调色后的 src 图像，生成更贴合 dst 色彩的人脸" },
      { k: "random_occlusion", l: "随机遮挡", t: "sw", v: 0,
        d: "随机遮挡输入图像的一部分、重建目标不变：让模型在信息缺失（被挡住）的情况下也能解码出人脸" },
      { k: "random_noise", l: "随机噪点", t: "sw", v: 0,
        d: "给输入图像随机加噪声、重建目标不变：让模型在噪点严重时也能解码出清晰的人脸" },
      { k: "random_color_alg", l: "偏色算法", t: "sel", o: ["none", "direct", "rct", "mt", "lct"], v: "none",
        d: "对输入图像随机偏色、重建目标不变：让模型无论输入什么颜色的人脸，都只解码出正常颜色的人脸" },
      { k: "random_color_power", l: "偏色强度", t: "num", v: "0.0", d: "0.0~1.0" },
      { k: "eyes_scale", l: "眼睛缩放", t: "num", v: "1.0", d: "0.25~2.0" }
    ]},
    { t: "后处理 / 融合（-e 分支）", note: "实验模块，需重启生效", rows: [
      { k: "detail_cond", l: "细节条件", t: "seg", o: ["delta", "none"], v: "none",
        d: "delta = 用 target−decoder 差异图当条件；none = 只用 decoder 特征 + 材质 FiLM" },
      { k: "detail_hf_power", l: "细节全频权重", t: "num", v: "1.3",
        d: "DetailHead 输出的全频 L1 权重（masked_training 时只算遮罩内）" },
      { k: "detail_pre_power", l: "增强前监督权重", t: "num", v: "0.5",
        d: "对 DetailHead 之前 decoder 原始输出加的同类全频 L1 权重（freeze_non_detail 时跳过）" },
      { k: "fusion_power", l: "Fusion 图像损失权重", t: "num", v: "0.0",
        d: "FusionHead 融合图对干净原图的全图 L1 权重（0 = 关闭融合损失）" },
      { k: "fusion_flow_power", l: "Flow 平滑正则权重", t: "num", v: "0.1",
        d: "flow 相邻像素差 + 幅度平方的正则权重，越大形变越平滑" },
      { k: "fusion_mask_power", l: "Flow 遮罩对齐权重", t: "num", v: "2.0",
        d: "把 input mask 用 flow 扭曲后对齐 pred mask 的边界加权 L1 权重" }
    ]},
    { t: "冻结层参数", rows: [
      { k: "freeze_non_detail", l: "只训练后处理(-e)", t: "sw", v: 0,
        d: "冻结 encoder / inter / decoder / skip，只训练 DetailHead 细节增强（仅 e 后缀有效，需重启生效）" },
      { k: "freeze_fusion_only", l: "只训练融合模块(-e)", t: "sw", v: 0,
        d: "冻结 encoder / inter / decoder / skip / DetailHead，只训练 FusionHead（仅 e 后缀有效，需重启生效）" },
      { k: "freeze_mask_only", l: "只训练 MaskUNet(-m)", t: "sw", v: 0,
        d: "冻结其余全部模块，只训练 U-Net 跳跃连接遮罩分支（仅 m 后缀有效，需重启生效）" },
      { k: "freeze_encoder", l: "冻结编码器", t: "sw", v: 0 },
      { k: "freeze_decoder_mask", l: "冻结遮罩解码器", t: "sw", v: 0 },
      { k: "freeze_inter_AB", l: "冻结 inter_AB", t: "sw", v: 0 },
      { k: "freeze_inter_B", l: "冻结 inter_B", t: "sw", v: 0 }
    ]}
  ];


  /* ------------------------------------------------------------
   * 冻结层：按架构只留相关的行
   *   df     → 冻结中间 / 冻结输出
   *   liae   → 冻结 inter_AB / 冻结 inter_B
   *   amp    → inter_AB + inter_B + 冻结源 + 冻结目标
   *   DFLarge / LIAELarge 在 4.1 已经移除，它们的参数（瓶颈 / A遮罩 / B遮罩 /
   *   共享 / 瓶颈B）一律不显示 —— 留着只会让人以为能开。
   * null = 所有架构都有。
   * ------------------------------------------------------------ */
  var FREEZE_ARCH = {
    freeze_encoder: null,
    freeze_decoder_mask: null,
    freeze_inter_AB: ["liae", "amp"],
    freeze_inter_B: ["liae", "amp"],
    freeze_inter: ["df"],
    freeze_decoder_dst: ["df"],
    freeze_inter_src: ["amp"],
    freeze_inter_dst: ["amp"],
    freeze_bottleneck: [],
    freeze_decoderA_mask: [],
    freeze_decoderB_mask: [],
    freeze_bottleneck_AB: [],
    freeze_bottleneck_B: []
  };
  /* 实验后缀分支对应的冻结开关：模块不存在就不显示对应行
     e = DetailHead + FusionHead（后处理 / 融合）
     m = 共享 MaskUNet */
  var FREEZE_SUFFIX = {
    freeze_non_detail: "e",
    freeze_fusion_only: "e",
    freeze_mask_only: "m"
  };

  function archOf(archi) {
    var a = String(archi || "").toLowerCase();      /* liae-ud / df-ud / amp */
    if (a.indexOf("liae") === 0) return "liae";
    if (a.indexOf("df") === 0) return "df";
    if (a.indexOf("amp") === 0) return "amp";
    return "";
  }

  function filterFreezeRows(root, archi) {
    if (!root) return;
    var arch = archOf(archi);
    if (!arch) return;                              /* 拿不到架构就别乱删 */
    var _parts = String(archi || "").toLowerCase().split("-");
    var _mod = _parts.length >= 3 ? _parts[2] : "";  /* df-udt-emc → emc */
    var _isLite = _mod.indexOf("l") >= 0;
    var _hasE = !_isLite && _mod.indexOf("e") >= 0;
    var _hasM = !_isLite && _mod.indexOf("m") >= 0;
    Array.prototype.forEach.call(root.querySelectorAll(".cfgrow[data-k]"), function (row) {
      var k = row.getAttribute("data-k");
      if (k in FREEZE_SUFFIX) {
        var want = FREEZE_SUFFIX[k];
        if ((want === "e" && !_hasE) || (want === "m" && !_hasM)) {
          row.remove();
          return;
        }
      }
      if (!(k in FREEZE_ARCH)) return;
      var allow = FREEZE_ARCH[k];
      if (allow === null) return;
      if (allow.indexOf(arch) < 0) row.remove();
    });
    /* 清完如果那张卡空了，就连卡一起收掉 */
    Array.prototype.forEach.call(root.querySelectorAll(".card"), function (c) {
      if (!c.querySelector(".cfgrow")) c.remove();
    });
  }

  window.__filterFreezeRows = filterFreezeRows;   /* mount() 在另一段 IIFE 里 */

  /* 训练中：给能热改的行挂一个「热」标记（只在这个模型真的在训练时才显示） */
  function markHotRows() {
    var box = $("cfgBox");
    if (!box) return;
    var m = window.__cfgModel;
    var lt = window.__lastTrain;
    /* 还没在训练页轮询过（比如直接进参数页 / 刷新后）→ __lastTrain 是空的，
       以前 live 恒为 false → 热改参数一个「热」字都不显示。补一枪状态查询再标。 */
    if (!lt && !window.__hotStatusBusy) {
      window.__hotStatusBusy = 1;
      fetch("/api/train/status").then(function (r) { return r.json(); }).then(function (d) {
        window.__hotStatusBusy = 0;
        window.__lastTrain = d;
        if (window.markHotRows) window.markHotRows();
      }).catch(function () { window.__hotStatusBusy = 0; });
    }
    var live = !!(lt && lt.running && m && lt.name === m.name);
    /* 训练在跑时主按钮的语义变了：不是「开始训练」，而是「应用参数」 */
    var startBtn = $("cfgStart");
    if (startBtn) startBtn.textContent = live ? "应用参数" : "开始训练";
    box.querySelectorAll(".cfgrow").forEach(function (row) {
      var lb = row.querySelector(".cl");
      if (!lb) return;
      /* 每一行都留一个固定宽的槽：有没有「热」都占同样的位置，
         这样说明文字的左边缘在整页是一条竖线（不然只有带热字的行被顶出去）。 */
      var slot = row.querySelector(".hotslot");
      if (!slot) {
        slot = document.createElement("span");
        slot.className = "hotslot";
        lb.insertAdjacentElement("afterend", slot);
      }
      var k = row.getAttribute("data-k");
      var tag = slot.querySelector(".hottag");
      var want = !!(live && window.HOT_KEYS && k && window.HOT_KEYS[k]);
      if (!want) {
        if (tag) tag.remove();
        row.classList.remove("hot");
        return;
      }
      row.classList.add("hot");
      if (!tag) {
        var s = document.createElement("span");
        s.className = "hottag";
        s.textContent = "热";
        s.title = "训练中改这一项会立即生效";
        slot.appendChild(s);
      }
    });
  }
  window.markHotRows = markHotRows;

  function openCfg(m) {
    var box = $("cfgBox");
    if (!box) return;
    /* 没传模型时退到列表第一个 —— 刷新页面、或用 #train-cfg 直达时 m 是空的，
       以前会渲染出一张没有参数、显存条永远「正在读取」的空页（因为 __cfgModel
       是 null，paintVram 补不到 resolution）。列表里只要有一个模型就用它兜底。 */
    if (!m) {
      try { m = (window.MODELS || [])[0] || null; } catch (e) { m = null; }
    }
    window.__cfgModel = m || window.__cfgModel || null;   /* 冻结层过滤要知道当前架构 */
    window.__cfgArchi = (m && m.archi) || window.__cfgArchi || "";
    /* 记下这张页面是给哪个模型渲染的：go("train-cfg") 靠它判断是否需要重开
       （以前只看 cfgBox 空不空 —— 换了个模型再进参数设置，页面还是旧的）。 */
    try { box.setAttribute("data-model", (m && m.name) || ""); } catch (e) {}
    /* 回填请求的序号：连续 openCfg 时晚到的旧响应不能把新模型的回填冲掉 */
    var __cfgSeq = (window.__cfgSeq = (window.__cfgSeq || 0) + 1);

    /* 补充参数不再塞进 CFG_GROUPS：TrainExtra.mount() 会把它们并进同名卡片，
       这里只管渲染原有的分组，避免同一批参数出现两遍。 */

    box.innerHTML = "";

    /* 上一个模型的迁移提示不能留在页面上：先清掉，等 /config 回来再按这次的结果画。
       （新格式 dat 的 legacy.detected=false，一路清空，页面上什么都不多出来。） */
    try {
      if (window.LegacyNotice) window.LegacyNotice.clear(document.getElementById("cfgLegacy"));
    } catch (e) { /* 提示层失败不能挡住参数页 */ }

    CFG_GROUPS.forEach(function (g) {
      /* 标了 ro 的分组（模型架构参数）内容和顶部"模型结构"只读卡完全重复：
         名字/分辨率/archi/e_dims/ae_dims/d_dims/d_mask_dims 一模一样。
         以前两处都画，页面上连着两块一样的信息，看着就是"混乱"。 */
      if (g.ro) return;
      var card = document.createElement("div");
      card.className = "card";
      var hd = document.createElement("div");
      hd.className = "cardhd";
      hd.innerHTML = "<b>" + g.t + "</b>" + (g.note ? '<span class="hint">' + g.note + "</span>" : "");
      card.appendChild(hd);

      (g.rows || []).forEach(function (r) {
        var row = document.createElement("div");
        row.className = "cfgrow" + ((g.ro || (!Array.isArray(r) && r.ro)) ? " ro" : "");

        /* 每行都带上 data-k：既给搜索/定位用，也让补齐块能按锚点插入
           （之前行上没有 data-k，after:"dst" 找不到锚点，只能落到卡片末尾）。 */
        if (r.k) row.setAttribute("data-k", r.k);

        if (!Array.isArray(r) && r.t === "path") {
          row.className += " cfgpathrow";
          /* 值用 <input>：路径行本身就该能直接改字（以前是 <span>，
             点上去没反应，看起来像"编辑框但打不了字"）。 */
          row.innerHTML = '<div class="inp mono pathinp cfgpath" style="flex:1 1 auto;width:auto;min-width:0">' +
            '<span class="lb">' + r.l + "</span>" +
            '<input class="pathval" spellcheck="false" autocomplete="off">' +
            '<span class="pill iconpill" title="选择目录"><svg class="ic"><use href="#i-folder"/></svg></span>' +
            "</div>";
          var pv = row.querySelector(".pathval");
          pv.value = r.v || "";
          if (r.k) pv.dataset.cfg = r.k;
          row.querySelector(".iconpill").addEventListener("click", function () {
            toast("选择目录", "文件选择器还没接", "info");
          });
          card.appendChild(row);
          return;
        }

        if (Array.isArray(r)) {
          var val = m ? (m[r[1]] || "—") : "—";
          row.innerHTML = '<span class="cl">' + r[0] + '</span><span class="cv">' + val + "</span>";
          card.appendChild(row);
          return;
        }

        row.innerHTML = '<span class="cl">' + r.l + "</span>" +
          '<span class="cd">' + (r.d || "") + "</span>" +
          '<span class="cc"></span>';
        var cc = row.querySelector(".cc");

        if (r.t === "num") {
          var inp = document.createElement("input");
          inp.className = "inp";
          inp.value = r.v;
          if (r.k) inp.dataset.cfg = r.k;
          /* 显示层换算：界面上填的是「倍数」，dat 里存的是引擎要的原始权重 */
          if (r.mul && Number(r.mul) !== 1) inp.dataset.mul = String(r.mul);
          /* 上限：身份损失填过头会直接 mode collapse（实测 1.0 就够塌），
             失焦时先纠正用户看到的数字，提交时再兜一次。 */
          if (r.max != null) {
            inp.dataset.max = String(r.max);
            inp.addEventListener("change", function () {
              var _n = Number(inp.value);
              if (!isFinite(_n)) { inp.value = String(inp.dataset.v0 || r.v); return; }
              if (_n < 0) inp.value = "0";
              else if (_n > Number(r.max)) inp.value = String(r.max);
            });
          }
          inp.dataset.v0 = String(inp.value);
          cc.appendChild(inp);
        } else if (r.t === "seg") {
          var seg = document.createElement("div");
          seg.className = "seg";
          if (r.k) seg.dataset.cfg = r.k;          /* 之前漏了这行：seg 既不被回填也不进 patch */
          /* ★ 选中项按 r.v（声明的默认值）来，不是「永远第一个」。
             原来写的是 if (i === 0) —— 结果 precision 的选项是
             ["fp32","bf16","fp16","fp8"]，第 0 个刚好是 fp32，于是新建模型时
             精度控件永远显示 fp32、r.v:"bf16" 被静默丢掉。用户不手动点一下
             就是 fp32 训练（慢 2.5 倍）。下面 sel 分支一直是对的（sel.value = r.v），
             只有 seg 漏了这一步。 */
          r.o.forEach(function (o, i) {
            var b = document.createElement("b");
            b.textContent = o;
            b.dataset.v = o;                       /* 业务值取这个，别取 textContent（会被翻译） */
            if (String(o) === String(r.v)) { b.className = "on"; seg.dataset.v0 = String(o); }
            b.addEventListener("click", function () {
              Array.prototype.forEach.call(seg.children, function (x) { x.classList.remove("on"); });
              b.classList.add("on");
            });
            seg.appendChild(b);
          });
          /* 兜底：r.v 不在 o 里（或没声明 r.v）时选第一个，别让控件空着。
             空着的 seg 在 collectCfgPatch 里会被整键跳过（它要求有 b.on），
             那个键就从 patch 里消失、后端只能用它自己的默认值。 */
          if (!seg.querySelector("b.on") && seg.firstChild) {
            seg.firstChild.className = "on";
            seg.dataset.v0 = String(seg.firstChild.dataset.v);
          }
          cc.appendChild(seg);
        } else if (r.t === "sel") {
          var sel = document.createElement("select");
          sel.className = "mgsel";
          if (r.k) sel.dataset.cfg = r.k;
          (r.o || []).forEach(function (o) {
            var op = document.createElement("option");
            /* o 可以是字符串，也可以是 { v, l }：显示名与存的值分开 */
            var ov = (o && typeof o === "object") ? o.v : o;
            var ol = (o && typeof o === "object") ? o.l : o;
            op.value = String(ov);
            op.textContent = ol;
            sel.appendChild(op);
          });
          cc.appendChild(sel);
          /* 选中值要在**挂到文档之后**设：先设 value 再 append，浏览器会把选中态重置掉，
             结果是下拉框空着、提交时 face_type 变空串。 */
          sel.value = String(r.v);
          if (sel.selectedIndex < 0) sel.selectedIndex = 0;
          sel.dataset.v0 = String(sel.value);
          if (r.ro) {
            /* 结构性参数（face_type）：值照样从 dat 回显，但不许改 ——
               以前这里是可点的下拉框，点了保存却永远存不进去（假象）。 */
            sel.disabled = true;
            sel.dataset.ro = "1";
            sel.title = "创建后不可改：要换人脸类型只能新建模型";
          }
        } else if (r.t === "info") {
          /* 只读的"参数行"：长得像参数，但不能写。用来在参数之间插一条标尺，
             比如损失卡里那句「重建损失 = 1.00 基准」。 */
          var inf = document.createElement("span");
          inf.className = "cv infoval";
          inf.textContent = r.v == null ? "" : String(r.v);
          cc.appendChild(inf);
          row.classList.add("ro");
        } else if (r.t === "preset") {
          /* 档位 + 手填：点档位把值写进右边那个数字框，手改数字则取消档位高亮。
             真正提交的是 num（data-cfg 打在它身上），档位只是快捷键 ——
             这样老 dat 里的任意数值都能原样回显，不会被档位吃掉。 */
          var pseg = document.createElement("div");
          pseg.className = "seg presetseg";
          var pinp = document.createElement("input");
          pinp.className = "inp presetnum";
          pinp.value = r.v;
          if (r.k) pinp.dataset.cfg = r.k;
          pinp.dataset.v0 = String(pinp.value);
          (r.o || []).forEach(function (o) {
            var b = document.createElement("b");
            b.textContent = o.l;
            b.dataset.v = String(o.v);
            if (String(r.v) === String(o.v)) b.className = "on";
            b.addEventListener("click", function () {
              Array.prototype.forEach.call(pseg.children, function (x) { x.classList.remove("on"); });
              b.classList.add("on");
              pinp.value = o.v;
              pinp.dataset.dirty = "1";
            });
            pseg.appendChild(b);
          });
          pinp.addEventListener("input", function () {
            var cur = String(pinp.value).trim();
            Array.prototype.forEach.call(pseg.children, function (x) {
              x.classList.toggle("on", String(x.dataset.v) === cur);
            });
          });
          cc.appendChild(pseg);
          cc.appendChild(pinp);
        } else if (r.t === "sw") {
          var sw = document.createElement("div");
          sw.className = "sw" + (r.v ? " on" : "");
          if (r.k) sw.dataset.cfg = r.k;
          sw.dataset.v0 = sw.classList.contains("on") ? "1" : "0";
          /* data-bound 必须打上：TrainExtra.mount() 会给「所有没绑过的 .sw」再挂一个
             click → 两个监听各 toggle 一次，等于抵消 —— 表现就是"开关拨不动"。 */
          sw.setAttribute("data-bound", "1");
          sw.addEventListener("click", function () { sw.classList.toggle("on"); });
          cc.appendChild(sw);
        }
        card.appendChild(row);
      });

      box.appendChild(card);
    });

    /* 结构卡在这里补一次：以前只靠 window.openCfg 的外层包装，
       而那个包装是在脚本加载时就抓走的 —— 只要 openCfg 定义得比包装晚，
       或者别的模块又包了一层，结构卡就不会出现（页面上只剩搜索框 + 参数卡）。
       现在由 openCfg 自己负责，谁调用都有效。 */
    try { filterFreezeRows(box, (m && m.archi) || window.__cfgArchi || ""); } catch (e) { /* 过滤失败就全留着 */ }

    try { if (window.__enhanceSelects) window.__enhanceSelects(box); } catch (e) { /* 增强失败不影响页面 */ }

    /* 感知损失要的 VGG16 权重在不在本地：填了却没权重 = 静默不生效（引擎只在
       日志里说一句），这是最容易被当成「这个参数没用」的坑，所以直接标在行上。 */
    try {
      fetch("/api/vgg_weight").then(function (r) { return r.json(); }).then(function (j) {
        if (!j || j.ok) return;
        var el = box.querySelector('[data-cfg="vgg_perceptual_power"]');
        var row = el && el.closest ? el.closest(".cfgrow") : null;
        if (!row) return;
        row.classList.add("warnrow");
        /* 不往说明里塞字：那一行本来就有 80 多字，再加前缀会顶到 100 字、
           把行高撑成两行。用一个 ⚠ 图标 + tooltip 表达同样的事。 */
        var cc = row.querySelector(".cc");
        /* 也认 .okmark：成功态会换过去，只查 .warnmark 的话重渲染会重复插入一个 ✓ */
        if (cc && !cc.querySelector(".warnmark, .okmark")) {
          var wm = document.createElement("span");
          wm.className = "warnmark";
          wm.textContent = "⚠";
          wm.style.cursor = "pointer";
          wm.setAttribute("data-tip", "本地没有 VGG16 权重，填了不会生效\n" + j.path
            + "\n\n点击图标下载（约 528 MB，下好就能用）");

          /* 点一下就开始拉权重。下载在服务端后台线程里跑，这里轮询进度，
             并把 tip 钉住 —— 不然鼠标一移开、或者点下去触发 mousedown，
             tip 立刻就没了，用户根本看不到进度。 */
          wm.addEventListener("click", function (e) {
            e.preventDefault();
            e.stopPropagation();
            if (wm.getAttribute("data-vgg-busy") === "1") return;
            wm.setAttribute("data-vgg-busy", "1");
            wm.textContent = "⏳";

            function fmtSize(b) {
              if (!b) return "0 MB";
              if (b >= 1073741824) return (b / 1073741824).toFixed(2) + " GB";
              return (b / 1048576).toFixed(1) + " MB";
            }
            function fmtEta(sec) {
              if (!sec || sec <= 0) return "";
              if (sec < 60) return Math.round(sec) + " 秒";
              if (sec < 3600) return Math.round(sec / 60) + " 分钟";
              return (sec / 3600).toFixed(1) + " 小时";
            }
            function setTip(txt) {
              wm.setAttribute("data-tip", txt);
              /* tip 正在显示时改属性不会自动重画，摘掉 pin 再钉一次强制刷新 */
              if (window.__tipPin) window.__tipPin(wm);
            }
            function finish(ok, extra) {
              wm.removeAttribute("data-vgg-busy");
              if (ok) {
                wm.textContent = "✓";
                /* 换成主题色。class 还挂着 warnmark 的话这个 ✓ 会是 --bad（红），
                   和「已就位」的语义正好相反。 */
                wm.className = "okmark";
                wm.style.cursor = "default";
                setTip("VGG16 权重已就位，感知损失可以用了\n" + j.path);
                row.classList.remove("warnrow");
              } else {
                wm.textContent = "⚠";
                setTip("下载失败：" + (extra || "未知原因") + "\n" + j.path
                       + "\n\n可以手动把文件放到这个位置");
              }
            }

            setTip("正在准备下载…");
            fetch("/api/vgg_weight/download", { method: "POST" })
              .then(function (r) { return r.json(); })
              .then(function (d) {
                if (d && d.already) { finish(true); return; }
                poll();
              })
              .catch(function () { finish(false, "请求没发出去"); });

            function poll() {
              fetch("/api/vgg_weight/progress")
                .then(function (r) { return r.json(); })
                .then(function (p) {
                  if (p.error) { finish(false, p.error); return; }
                  if (p.ok && !p.running) { finish(true); return; }
                  var pct = (p.total > 0) ? Math.floor(p.done * 100 / p.total) : 0;
                  var lines = ["正在下载 VGG16 权重 " + pct + "%",
                               fmtSize(p.done) + " / " + fmtSize(p.total)];
                  /* 这条 CDN 在国内实测只有 0.06~0.08 MB/s（限速），528 MB 要跑
                     1.8~2.6 小时。不把速度和剩余时间摆出来，用户会以为卡死了。 */
                  if (p.speed && p.speed > 1) {
                    lines.push((p.speed / 1048576).toFixed(2) + " MB/s"
                               + (p.eta > 0 ? (" · 还要 " + fmtEta(p.eta)) : ""));
                  }
                  if (p.resumed_from && p.resumed_from > 0) {
                    lines.push("（从 " + fmtSize(p.resumed_from) + " 处续传）");
                  }
                  lines.push("", "下完会自动变成 ✓。中断了再点一次会接着下，不会从头开始。");
                  setTip(lines.join("\n"));
                  setTimeout(poll, 800);
                })
                .catch(function () { setTimeout(poll, 1500); });
            }
          });

          cc.insertBefore(wm, cc.firstChild);
        }
        try { if (window.__cfgVggMissing) window.__cfgVggMissing(j.path); } catch (e) {}
      });
    } catch (e) { /* 权重检查失败不能挡住参数页 */ }

    try {
      /* ★ nmReadonlyPanel 定义在 40-train-extra 的 IIFE 里（本来就取不到，typeof 恒为
         "undefined"）—— 于是「模型结构」卡只有走 40-train-extra 包装过的
         window.openCfg 时才会出现；模型卡片「参数」按钮调的是裸 openCfg，
         从那条路进来就看不到模型的名字/架构/分辨率/维度/已训练。
         现在 40-train-extra 把它挂到 window 上，这里直接拿。 */
      var _nmFn = window.nmReadonlyPanel || (typeof nmReadonlyPanel === "function" ? nmReadonlyPanel : null);
      if (_nmFn) _nmFn(m || window.__cfgModel || (window.MODELS || [])[0] || null);
    } catch (e) { /* 结构卡失败不影响参数页 */ }

    var sub = $("cfgSub");
    if (sub) sub.textContent = m ? ("正在配置 " + m.name + "，确认后开始训练。") : "训练前确认参数。";
    if ($("cfgHint") && m) $("cfgHint").textContent = "当前 iter " + fmt(m.iter) + " · " + (m.archi || "");
    if (window.I18N) window.I18N.refresh();
    go("train-cfg");

    /* 回填一批控件：opts = /config 返回的 dat options。
       onlyNew=true 时只填「还没有基线」的行 —— TrainExtra 的「设备」卡是
       openCfg 之后 80ms 才挂上来的（见 mount 里的 setTimeout），这批行在第一次
       回填时还不存在，不补一次的话它们永远停在写死的默认值上：
       dat 里 device="auto"，下拉框却一直显示 "0"，用户以为改完没生效。 */
    function fillCfgRows(opts, onlyNew) {
      if (!opts) return 0;
      var filled = 0;
      box.querySelectorAll("[data-cfg]").forEach(function (el) {
        /* 以前判据是 v0：补充块的行在建的时候就写了 v0（来自写死的默认值），
           于是晚到的那次 onlyNew 回填把它们整批跳过 —— 表现就是「重启后仍是默认值」。
           现在按「有没有真的被 dat 填过」判断。 */
        if (onlyNew && el.dataset.filled === "1") return;
        var k = el.dataset.cfg, v = opts[k];
        if (k === "target_batch" && (v === undefined || v === null || Number(v) === 0)) {
          var _b0 = Number(opts.batch_size) || 1, _a0 = Number(opts.accum_steps) || 1;
          v = _a0 > 1 ? _b0 * _a0 : 0;
        }
        if (v === undefined) {
          /* dat 里没有这个键（老模型没存过 / 新建时没写）：
             标记一下，别给它记基线 —— 否则用户改成界面默认值会被判成"没改"，
             这个值永远存不进模型（"最大备份数填 3 不生效"就是这么来的）。 */
          el.dataset.missing = "1";
          return;
        }
        delete el.dataset.missing;
        filled++;
        /* ★ 用户已经动过的行（dirty）不回填：/config 是异步的，晚到的一次回填
           会把刚输入的值冲回 dat 里的旧值 —— 用户看着改了，保存时 patch 带的
           却是旧值，后端算出 changed=0 → 「参数还是原来的值 / 无改动」。 */
        if (el.dataset.dirty === "1") { el.dataset.filled = "1"; return; }
        if (el.tagName === "INPUT") {
          var _mulF = Number(el.dataset.mul || 1);
          var _shown = (typeof v === "number" && _mulF !== 1)
            ? Math.round((v / _mulF) * 1e6) / 1e6 : v;
          el.value = _shown;
          /* 档位行的数字框改完要让档位高亮跟上，否则回填后显示"关"、实际是 0.15 */
          if (el.classList.contains("presetnum")) {
            try { el.dispatchEvent(new Event("input", { bubbles: true })); } catch (e) {}
          }
        }
        else if (el.tagName === "SELECT") {
          /* 短码必须照 4.0 引擎的原表（Model_SAEHD:195 就是 ["h","mf","f","wf","head"]）。
             以前这里写的是 wf/ff/hf：face_type="f" 的模型在框里显示成第一项
             whole_face —— 只读行显示错的值比空白更误导。ff/hf 留着容忍早期写过的值。 */
          var _ALIAS = { h: "half_face", mf: "midfull_face", f: "full_face",
                         wf: "whole_face", head: "head",
                         ff: "full_face", hf: "half_face" };
          var sv = String(v);
          el.value = sv;
          if (el.selectedIndex < 0 && _ALIAS[sv.toLowerCase()]) el.value = _ALIAS[sv.toLowerCase()];
          /* 设备：必须在下面那句兜底之前过一遍守卫 —— 一旦 selectedIndex<0 被改成 0，
             「存的是 GPU 1 但本机只有 GPU 0」就变成了「用户选了自动」，看不出来了。 */
          if (el.__ddSync) el.__ddSync();   /* 主题化下拉的标签跟着值走 */
          if (el.dataset.cfg === "device" && window.__devGuard) window.__devGuard(el, sv);
          if (el.selectedIndex < 0) el.selectedIndex = 0;
        }
        else if (el.classList.contains("sw")) el.classList.toggle("on", !!v);
        else if (el.classList.contains("seg")) {
          /* 按 data-v 比，不看 textContent —— 切到英文后文案变了，比文本永远不匹配 */
          var hit = false;
          Array.prototype.forEach.call(el.children, function (b) {
            var bv = String(b.dataset.v !== undefined ? b.dataset.v : b.textContent);
            /* 数字要按数值比：dat 里存的是 float 1.0，分段控件的 token 是字符串 "1.0"，
               直接比字符串会一个都不亮（表现是这一行看着"没选中"）。 */
            var same = bv === String(v) ||
              (bv !== "" && String(v).trim() !== "" &&
               isFinite(Number(bv)) && isFinite(Number(v)) && Number(bv) === Number(v));
            if (same) hit = true;
            b.classList.toggle("on", same);
          });
          /* 存的是布尔（比如 use_bf16 -> 1/0），按 开/关 兜一次 */
          if (!hit && el.children.length === 2) {
            var onIdx = (v === true || v === 1 || v === "1") ? 0 : 1;
            Array.prototype.forEach.call(el.children, function (b, i) {
              b.classList.toggle("on", i === onIdx);
            });
          }
        }
        el.dataset.filled = "1";
      });

      /* 「已读入 N 项」按当前页面上真实填上的行数算：补充块（TrainExtra）的行
         可能比这次回填晚到，晚到的那批由下面的 __fillCfgRows 再补一次。 */
      var hint = document.getElementById("cfgHint");
      if (hint) {
        /* 先记下原始文案：openCfg 每重画一次都会拉一遍配置，直接往后追加会叠成
           "已读入 46 项真实参数 · 已读入 46 项真实参数"。 */
        if (!hint.dataset.base) {
          hint.dataset.base = (hint.textContent || "").replace(/\s*·\s*已读入 \d+ 项真实参数\s*$/, "");
        }
        var total = 0;
        box.querySelectorAll("[data-cfg]").forEach(function (el) {
          if (el.dataset.missing !== "1" && el.dataset.v0 !== undefined) total++;
        });
        hint.textContent = hint.dataset.base + " · 已读入 " + Math.max(filled, total) + " 项真实参数";
      }
      return filled;
    }
    window.__fillCfgRows = fillCfgRows;   /* TrainExtra 补挂的行要用它再填一次 */
    window.__cfgOpts = null;

    /* 拉真实的 *_data.dat options 回填 —— 页面上的值不再是写死的默认值 */
    if (m && m.name) {
      fetch("/api/models/" + encodeURIComponent(m.name) + "/config")
        .then(function (r) { return r.ok ? r.json() : null; })
        .then(function (d) {
          if (__cfgSeq !== window.__cfgSeq) return;      /* 旧请求，丢弃 */
          if (!d || !d.options) return;
          var opts = d.options;
          window.__cfgOpts = opts;         /* 给晚挂的行（设备卡）留一份 */
          fillCfgRows(opts, false);
          /* 回填完真实参数，把「初始值」重记一遍：之后只有用户真改过的才算改过 */
          if (window.syncCfgBaseline) window.syncCfgBaseline();

          /* TF 时代（DFL 1.x/2.0）的 dat：后端（server/_legacy.py）已经把 options 翻成
             4.1 的键，这里只负责把「迁了几项、还要不要转权重」放在页面顶部，
             一行 + 可展开明细。新格式 dat 传进来的 legacy.detected=false，这行不会出现。 */
          try {
            if (window.LegacyNotice) {
              window.LegacyNotice.render(document.getElementById("cfgLegacy"), d.legacy);
            }
          } catch (e) { console.warn("legacy notice failed", e); }

          /* 设备下拉的选项是 /api/devices 回来后才填的，可能在这次回填之后：
             等它到货时把「还没有基线」的行再填一遍（否则设备行永远停在默认值）。 */
          setTimeout(function () {
            if (__cfgSeq !== window.__cfgSeq) return;    /* 期间又开了别的模型 */
            var n = fillCfgRows(window.__cfgOpts, true);
            if (n && window.syncCfgBaseline) window.syncCfgBaseline();
            /* ★ 回填完（含晚到的设备卡那一轮）必须重算一次显存。
               go() 里那次 paintVram 是在切页后 0ms 调的，那时 /config 还没回来、
               precision 等控件还是空的，CFG_VALS() 读不到就回落成 fp32 ——
               表现是「刚进参数页显示 14 GB，手动切一下精度才变正常」。 */
            if (window.paintVram) window.paintVram();
          }, 0);
        })
        .catch(function (e) { console.warn("config load failed", e); });
    }

    /* 补充参数并由 TrainExtra.mount() 并入同名卡片。
       以前是靠包装 window.openCfg 来实现的，但那份包装没生效（__trainExtra 一直是 false），
       于是每次重渲染都把补充项弄丢。直接在这里调，顺序上不可能错。 */
    if (window.TrainExtra && typeof window.TrainExtra.mount === "function") {
      try { window.TrainExtra.mount(); } catch (e) {}
    }
    /* 补充区的行是上面 mount() 才插进来的，第一次标记扫不到 —— 渲染完再补一次 */
    setTimeout(function () { if (window.markHotRows) window.markHotRows(); }, 0);
  }
  window.openCfg = openCfg;
