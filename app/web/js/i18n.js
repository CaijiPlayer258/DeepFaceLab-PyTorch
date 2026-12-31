/* 界面文案的中英映射。按"整句"匹配，不改 DOM 结构。
 * 只翻译含中文的文本节点；切回中文时从 orig 里恢复原值。
 */
(function () {
  "use strict";
  var DICT = {
  "主页": "Home",
  "提取器": "Extractor",
  "数据处理": "Processor",
  "训练器": "Trainer",
  "合成器": "Merger",
  "工具": "Tools",
  "设置": "Settings",
  "关于": "About",
  "上；导航选中、焦点环、输入框、卡片全部走中性灰阶。": "— nav selection, focus rings, inputs and cards stay on the neutral ramp.",
  "进度条": "progress bars",
  "（开始提取 / 开始训练 / 继续训练）和": "(Start extraction / Start training / Resume) and",
  "主按钮": "primary buttons ",
  "主题色只出现在": "Theme color only appears on",
  "天蓝": "Sky",
  "暗紫灰": "Violet muted",
  "淡紫蓝": "Lavender",
  "紫（深）": "Violet deep",
  "紫（亮）": "Violet",
  "绿": "Green",
  "红": "Red",
  "琥珀黄": "Amber",
  "8 色盘点缀 · 单个控件里不超过 2 个 · 语义固定（悬停看用途）": "8-color accent set · max 2 per control · fixed meaning (hover for usage)",
  "辅助色": "Accents",
  "只用于标签和图标，不做大面积背景、不进正文（浅 / 深）": "Tags and icons only — no large fills, never in body text (light / dark)",
  "状态色": "Status",
  "同一套 token 的深色取值": "Same tokens, dark values",
  "中性 · 深色": "Neutral · dark",
  "表面层次与文字，界面主体全靠这一组拉开": "Surfaces and text — the whole UI's depth comes from this set",
  "中性 · 浅色": "Neutral · light",
  "9 档色阶（OKLCH 生成，50 = 种子）· 仅用于主按钮与进度条": "9 tones (OKLCH, 50 = seed) · primary buttons and progress bars only",
  "品牌色": "Brand",
  "Linear 色系 · 种子 #5D6CCF · 规范见 UI设计规范.md §1": "Linear palette · seed #5D6CCF · spec in UI设计规范.md §1",
  "色板": "Palette",
  "提取器完工：检测器 RetinaFace_10g / TinyMog 双档、动态分辨率对齐、越界填黑、帧跳跃语义修正（1 = 逐帧）、四格实时统计": "Extractor shipped: dual detectors (RetinaFace_10g / TinyMog), dynamic-resolution alignment, black padding, frame-skip fixed (1 = every frame), four live stats",
  "界面布局与交互设计完成：参数页四段式（标签 · 说明 · 控件）、吸顶搜索、吸底操作条、下拉框主题化、按架构过滤冻结层、设备下拉直显 GPU 型号": "UI layout & interaction done: 4-part param rows (label · hint · control), sticky search, sticky action bar, themed dropdowns, arch-filtered freeze layers, GPU names in the device picker",
  "按完成时间倒序": "Newest first",
  "里程碑": "Milestones",
  "关于界面": "Interface build",
  "深色模式": "Dark mode",
  "浅色模式": "Light mode",
  "切换深浅色": "Toggle theme",
  "折叠侧边栏": "Collapse sidebar",
  "展开侧边栏": "Expand sidebar",
  "最小化": "Minimize",
  "最大化": "Maximize",
  "关闭": "Close",
  "开始一个新工程": "Start a new project",
  "界面重写": "UI rewrite",
  "天前": "days ago",
  "查看全部": "View all",
  "页面改为侧边栏仪表盘": "Sidebar dashboard layout",
  "数据处理改成三级渐进": "Processing uses progressive disclosure",
  "模块 → 模式 → 参数": "Modules → Modes → Parameters",
  "提取器只剩 5 个参数": "Extractor trimmed to 5 parameters",
  "检测器固定为": "Detector fixed to",
  "所有 WebUI 端口集中到设置页": "All WebUI ports now live in Settings",
  "改完立即生效": "Takes effect immediately",
  "提取": "Extract",
  "训练": "Train",
  "合成": "Merge",
  "从视频或图片目录里裁出对齐后的人脸": "Crop aligned faces from videos or image folders",
  "让模型学会你给的那张脸": "Teach the model the face you gave it",
  "把训练好的脸贴回原视频": "Paste the trained face back onto the video",
  "继续上次": "Continue last",
  "继续训练": "Resume training",
  "最近的数据集": "Recent datasets",
  "张": "images",
  "人脸提取": "Face extraction",
  "路径": "Paths",
  "输入": "Input",
  "输出": "Output",
  "选择目录": "Choose folder",
  "参数": "Parameters",
  "质量档": "Quality",
  "高质量": "High",
  "快速": "Fast",
  "检测角度": "Rotation",
  "帧跳跃": "Frame skip",
  "开始提取": "Start extraction",
  "正在处理 · 视频与图片混合目录": "Processing · mixed video/image folder",
  "检测帧速度": "Detection FPS",
  "输出脸速度": "Faces / sec",
  "文件进度": "Files",
  "张/秒": "faces/s",
  "就绪": "Ready",
  "当前数据集": "Current dataset",
  "换数据集": "Change dataset",
  "打开一个文件夹以继续": "Open a folder to continue",
  "选择已对齐的人脸集目录": "Choose an aligned faceset folder",
  "打开数据集": "Open dataset",
  "最近": "Recent",
  "过滤器": "Filter",
  "排序器": "Sorter",
  "角度可视化": "Angle view",
  "遮罩应用": "Apply mask",
  "模糊 · 坏图 · 重复": "Blur · Broken · Duplicates",
  "清晰度 · 角度 · 时间": "Sharpness · Angle · Time",
  "偏航 · 俯仰": "Yaw · Pitch",
  "推理 · 平滑": "Inference · Smooth",
  "模糊筛选": "Blur filter",
  "重复图": "Duplicates",
  "合并子文件夹": "Merge subfolders",
  "错脸": "Wrong face",
  "坏图": "Broken",
  /* ---- 遮挡率排序器（数据处理 · 只排序不删） ---- */
  "遮挡率（排序）": "Occlusion (ranked)",
  "68 点凸包（不含眉毛）内 XSeg 遮罩的软面积占比：100% = 整张脸被挡住，0% = 一点没挡。只排序，移走要你确认": "Soft XSeg-mask coverage inside the 68-pt hull (eyebrows excluded): 100% = face fully covered, 0% = nothing covering it. Ranking only — moving files needs your confirmation",
  "遮挡率排序": "Occlusion ranking",
  "撤销": "Undo",
  "中位": "Median",
  "最大": "Max",
  "未参与": "Skipped",
  "没有 68 点 landmarks（不是 DFLJPG）": "No 68-point landmarks (not a DFLJPG)",
  "没有 xseg 遮罩（APP15 里没有 xseg_mask）": "No xseg mask (no xseg_mask in APP15)",
  "凸包面积小于图面积 0.5%（点集失效）": "Hull smaller than 0.5% of the image (bad landmarks)",
  "文件读不出来或图片解不开": "File unreadable or image cannot be decoded",
  "读 landmarks 与 XSeg 遮罩…": "Reading landmarks and XSeg masks…",
  "遮挡率已排好": "Occlusion ranking ready",
  "遮挡率扫描失败": "Occlusion scan failed",
  "重扫失败": "Rescan failed",
  "正在移走…": "Moving…",
  "移动失败": "Move failed",
  "还原失败": "Restore failed",
  "没有凸包/遮罩的图算不出遮挡率，不参与统计": "Without hull or mask there is no occlusion figure — these stay out of the stats",
  "超过这个百分比就算遮挡": "Anything above this percentage counts as occluded",
  "只排序不删，超过阈值的才由用户点按钮移进 _trash": "Ranking only — nothing is removed until you click the button for items above the threshold",
  "清晰度": "Sharpness",
  "角度": "Angle",
  "时间": "Time",
  "散点图": "Scatter",
  "直方图": "Histogram",
  "XSeg 推理": "XSeg inference",
  "遮罩平滑": "Mask smoothing",
  "强度档位": "Strength",
  "处理方式": "Action",
  "移到 _trash": "Move to _trash",
  "直接删除": "Delete",
  "训练分辨率": "Train resolution",
  "分箱数": "Bins",
  "模型": "Model",
  "高": "High",
  "中": "Medium",
  "低": "Low",
  "平滑强度": "Smoothing",
  "阈值": "Threshold",
  "分段数": "Segments",
  "分组数": "Groups",
  "目标分辨率": "Target resolution",
  "判定阈值": "Detect threshold",
  "相似阈值": "Similarity threshold",
  "预计筛掉 96 张，剩 246 张": "About 96 will be filtered, 246 left",
  "按清晰度重命名 342 张": "Rename 342 files by sharpness",
  "在浏览器里打开可视化": "Open the visualization in your browser",
  "为 342 张生成遮罩": "Generate masks for 342 images",
  "开始处理": "Start",
  "全部": "All",
  "训练中": "Training",
  "已暂停": "Paused",
  "刚新建": "Just created",
  "未开始": "Not started",
  "搜索模型名": "Search models",
  "新建模型": "New model",
  "开始训练": "Start training",
  "删除": "Delete",
  "合成服务未启动": "Merge service stopped",
  "合成服务运行中": "Merge service running",
  "启动后在浏览器里打开工作台": "The workspace opens in your browser",
  "模型在网页里再选": "Models are picked inside the web workspace",
  "启动合成器": "Start merger",
  "停止服务": "Stop service",
  "模型导出": "Model export",
  "已导出 DFM": "DFM exported",
  "未导出": "Not exported",
  "导出中 62%": "Exporting 62%",
  "导出": "Export",
  "重新导出": "Re-export",
  "已在浏览器打开": "opened in your browser",
  "遮罩绘制": "Mask editor",
  "手工修 XSeg 遮罩": "Hand-fix XSeg masks",
  "改完直接写回数据集": "Writes straight back to the dataset",
  "端口": "Port",
  "打开遮罩绘制": "Open mask editor",
  "B 站下载": "Bilibili downloader",
  "下 B 站视频当素材": "Download Bilibili videos as source material",
  "登录后才能拿高码率": "Sign in to get high bitrate",
  "已登录": "Signed in",
  "打开下载器": "Open downloader",
  "色域迁移": "Color conversion",
  "杜比视界 / HDR 先转成普通色域再做提取": "Convert Dolby Vision / HDR to SDR before extraction",
  "不再内置 HDR 提取": "HDR extraction is no longer built in",
  "基于 FFmpeg · 输出到同目录": "Powered by FFmpeg · writes next to the source",
  "选择视频": "Choose video",
  "全局设置": "Settings",
  "WebUI 端口": "WebUI ports",
  "服务": "Service",
  "状态": "Status",
  "可用": "Available",
  "未启动": "Stopped",
  "端口被占用时自动顺延到下一个空闲端口": "Falls back to the next free port when occupied",
  "这里显示实际生效的号": "The number shown is the one actually in use",
  "B 站账号": "Bilibili account",
  "有效期至": "valid until",
  "清除 Cookie 并重新登录": "Clear cookie and sign in again",
  "GitHub 代理": "GitHub proxy",
  "自动更新走这个代理": "Updates go through this proxy",
  "留空则直连 —— 国内直连通常连不上": "Leave empty to connect directly",
  "建议用": "Recommended: paste the",
  "的系统代理并填这里": "system proxy address here",
  "语言": "Language",
  "人脸超分": "Face restore",
  "点击=单点 · Ctrl+点击=多点 · Alt+点击=负样本": "Click = point · Ctrl+click = add · Alt+click = negative",
  "点击=单点 · Ctrl+点击=多点 · Alt+点击=负样本。": "Click = point · Ctrl+click = add · Alt+click = negative.",
  "关（不做超分）": "Off (no face restore)",
  "GPEN-256": "GPEN-256",
  "GPL-3 开源许可协议": "GPL-3 open-source licence",
  "_cache/ 默认会被删掉": "_cache/ is deleted by default",
  "不同意，退出登录": "Disagree, sign out",
  "不得用于制作诈骗、诽谤、侮辱、伪造证据、冒充他人身份、传播违法信息等用途；不得用于侵害他人名誉权、隐私权、知识产权。": "Must not be used for fraud, defamation, insult, forged evidence, impersonation or spreading illegal content, nor to infringe reputation, privacy or intellectual property.",
  "但软件本体的代码不得闭源二次分发，不得用于商业售卖、商业性修改分发，须遵循 GPL-3 协议：分发时必须提供完整源代码并保留相同许可。": "The software's own code may not be redistributed as closed source, sold, or redistributed with commercial modifications. GPL-3 applies: distribution must include the complete source and keep the same licence.",
  "你使用本软件产出的所有内容（图片、视频、模型、工作流等）归你所有，同时由你承担全部责任。若产出内容违反你所在国家或地区的法律，与软件开发者无关。": "Everything you produce with this software (images, videos, models, workflows) is yours, and so is full responsibility for it. If the output breaks the law where you live, the developer is not involved.",
  "你使用的素材必须已获得肖像权授权。在未取得授权的情况下，将他人肖像用于训练或换脸，无论产出的内容是否正规、是否传播，都可能构成违法，请你务必知悉。": "Any material you use must have portrait-rights clearance. Training or swapping with someone's likeness without authorisation may be unlawful regardless of whether the output is proper or distributed — please be aware.",
  "你可以将本软件用于商业用途，例如影视级换脸、AI 短剧换脸；产出的素材、模型、成片均可用于商业项目并对外收费。": "You may use this software commercially, for example film-grade swaps or AI short dramas; the source material, trained models and finished videos may be used in paid commercial projects.",
  "使用前请阅读": "Read before use",
  "免责与条款变更": "Disclaimer and changes",
  "只有「B 站下载」等下载类功能需要联网，其余功能完全离线可用。": "Only download features such as Bilibili need a network; everything else works fully offline.",
  "同意并继续": "Agree and continue",
  "商业使用与代码许可": "Commercial use and code licence",
  "已跑 4h 12m": "Running 4h 12m",
  "开源软件 / 责任边界": "Open source / liability boundary",
  "成功后": "After success",
  "我已阅读并同意软件的": "I have read and agree to the software's",
  "我已阅读并知悉": "I have read and understood",
  "数据与联网": "Data and network",
  "未成年人应在监护人知情并同意的前提下使用本软件。": "Minors may use this software only with a guardian's knowledge and consent.",
  "本软件不收集你的任何数据：不上传素材、不统计使用行为、不接入分析服务。所有处理都在本机完成。": "This software collects nothing: no uploads, no usage analytics, no third-party services. All processing happens on your machine.",
  "本软件以开源形式发布，任何人都可以查看、修改、二次开发其代码。开发者无法控制他人对软件的修改与使用方式，也无法限制由此产生的行为。": "Released as open source, so anyone can inspect, modify and build on the code. The developer cannot control how others modify or use it, nor restrict what follows from that.",
  "条款可能随版本更新调整，继续使用即视为接受更新后的条款。": "These terms may change with new releases; continued use means you accept the updated version.",
  "检查更新": "Check for updates",
  "模块未能加载": "Module failed to load",
  "法律边界": "Legal boundaries",
  "版本与更新": "Version and updates",
  "禁止用途": "Prohibited uses",
  "肖像权与素材授权": "Portrait rights and material authorisation",
  "肖像权授权必须由你本人取得，本软件不会、也无法替你申请任何授权。": "Authorisation must be obtained by you; this software does not and cannot apply for it on your behalf.",
  "能力边界": "Scope and limits",
  "自动更新走这个代理。留空则直连 —— 国内直连通常连不上，建议用": "Auto-update goes through this proxy. Leave empty to connect directly — direct connections often fail in mainland China; use",
  "软件按「现状」提供，不对可用性、准确性或特定用途适用性作任何担保。因使用本软件产生的任何直接或间接损失，开发者不承担责任。": "Provided as is, with no warranty of availability, accuracy or fitness for a particular purpose. The developer is not liable for any direct or indirect loss arising from use.",
  "：本地运行、不收集数据、生成结果由我承担": ": runs locally, collects nothing, and I bear responsibility for generated results",
  "：肖像权授权与内容合规由我负责": ": I am responsible for portrait authorisation and content compliance",
  "中文": "中文",
  "English": "English",
  "版本": "Version",
  "界面": "UI",
  "推理": "Inference",
  "协议": "License",
  "作者": "Author",
  "自研控件": "custom widgets",
  "提取完成": "Extraction finished",
  "个文件": "files",
  "后端未连接": "Backend not connected",
  "请通过 app/engine/main.py 启动": "Launch through app/engine/main.py",
  "合成服务已启动": "Merge service started",
  "合成服务已停止": "Merge service stopped",
  "正在提取": "Extracting…"
};

  var orig = new WeakMap();
  var attrOrig = new WeakMap();
  var lang = "zh";

  function hasCJK(s) { return /[\u4e00-\u9fa5]/.test(s); }

  /* 统一查表：字典 → 去空白索引 → 正则。
     属性（title / placeholder / value）和文本节点必须走同一套，
     否则「帧 0 ~ 8」这类动态 tooltip 永远翻不到。 */
  function lookup(raw) {
    var one = String(raw).trim().replace(/\s+/g, " ");
    var hit = DICT[one] || SPACELESS[one.replace(/\s+/g, "")];
    if (hit) return hit;
    for (var pi = 0; pi < PATTERNS.length; pi++) {
      if (PATTERNS[pi][0].test(one)) return one.replace(PATTERNS[pi][0], PATTERNS[pi][1]);
    }
    return null;
  }

  /* 动态文案：数字会变，只能按模式替换 */
  var PATTERNS = [
    [/^(\d[\d,]*)\s*个模型 · 最新 (\S+) · iter ([\d,]+)$/, "$1 models · latest $2 · iter $3"],
    [/^(\d[\d,]*)\s*个已导出 DFM$/, "$1 DFM exported"],
    [/^停在 iter ([\d,]+)，上次训练于 (\d+) 小时前。$/, "Stopped at iter $1, last trained $2h ago."],
    [/^停在 iter ([\d,]+)，上次训练于 (\d+) 天前。$/, "Stopped at iter $1, last trained $2d ago."],
    [/^停在 iter ([\d,]+)，上次训练于 (\d+) 分钟前。$/, "Stopped at iter $1, last trained $2m ago."],
    [/^正在配置 (.+)，确认后开始训练。$/, "Configuring $1 — confirm to start training."],
    [/^当前 iter ([\d,]+) · (.+)$/, "iter $1 · $2"],
    [/^当前 (\d+) 条$/, "$1 messages"],
    [/^张$/, "images"],
    [/^(\d[\d,]*)\s*张$/, "$1 images"],
    [/^(\d[\d,]*)\s*个$/, "$1 items"],
    [/^(\d+)\s*秒前$/, "$1s ago"],
    [/^(\d+)\s*分钟前$/, "$1m ago"],
    [/^(\d+)\s*小时前$/, "$1h ago"],
    [/^(\d+)\s*天前$/, "$1d ago"],
    [/^(\d+)\s*\/\s*(\d+)\s*帧$/, "$1 / $2 frames"],
    [/^(\d+)\s*张人脸$/, "$1 faces"],
    /* 人脸库拖拽浮层（face_db.js 运行时拼出来的句子） */
    [/^移动 (\d+)\s*张到 (.+)$/, "Move $1 to $2"],
    [/^移入回收站 · (\d+)\s*张$/, "Move to trash · $1"],
    [/^已建库\s*(\d+)\s*张人脸$/, "$1 faces built"],
    [/^(\d+)\s*个模型 · 最新 (\S+) · iter ([\d,]+)$/, "$1 models · latest $2 · iter $3"],
    [/^(\d+)\s*个已导出 DFM$/, "$1 DFM exported"],
    [/^已跑 (\S+)$/, "Running $1"],
    [/^约 (\d+)\s*小时剩余$/, "~$1 h left"],
    [/^显存 ([\d.]+) \/ (\d+) GB$/, "VRAM $1 / $2 GB"],
    [/^剩 (\d+) GB · 模型 ([\d.]+) GB$/, "$1 GB free · model $2 GB"],
    [/^(\d+)\s*分钟前$/, "$1m ago"],
    [/^(\d+)\s*分钟后$/, "in $1m"],
    [/^(\d+)\s*\/\s*(\d+)\s*份$/, "$1 / $2"],
    [/^bs (\d+) · 显示 (\d+) 行$/, "bs $1 · $2 rows"],
    [/^(\d+)\s*条$/, "$1 messages"],
    [/^当前 (\d+)\s*条$/, "$1 messages"],
    [/^界面构建 (.+) · 客户端 (.+)$/, "Build $1 · client $2"],
    [/^(.+) · 客户端 (.+)$/, "$1 · client $2"],
    [/^已启用 · 端口 (\d+)$/, "Enabled · port $1"],
    [/^剪切 帧 (\d+) ~ (\d+)$/, "Cut frames $1 ~ $2"],
    [/^角度 ([\d,]+)$/, "Angles $1"],
    [/^帧 (\d+) ~ (\d+)$/, "Frames $1 ~ $2"],
    [/^人脸 帧 (\d+) ~ (\d+)$/, "Face frames $1 ~ $2"],
    [/^个模型 · 最新 (.+) · iter ([\d,]+)$/, "models · latest $1 · iter $2"],
    [/^个已导出 DFM$/, "exported DFM"],
    [/^个已导出 DFM · 最新 (.+)$/, "exported DFM · latest $1"],
    [/^(\d+)\s*张 · 散点图$/, "$1 points · scatter"],
    [/^(\d[\d,]*)\s*张$/, "$1 images"],
    [/^晚上好，(.+)$/, "Good evening, $1"],
    [/^早上好，(.+)$/, "Good morning, $1"],
    [/^下午好，(.+)$/, "Good afternoon, $1"],
    [/^停在 iter ([\d,]+)，上次训练于 (.+?)前。$/, "Stopped at iter $1, last trained $2 ago."],
    [/^继续训练 (.+)$/, "Resume $1"],
    [/^已跑 (.+)$/, "Running $1"],
    [/^剩余 (.+)$/, "$1 left"],
    [/^当前 (\d+)\s*条$/, "$1 messages"]
  ];

  /* 去空白的二级索引：跨行写的文案归一化后会在「、」「：」后面留一个空格，
     单空格 key 匹配不上。用去空白版本再查一次，命中率就上来了。 */
  var SPACELESS = {};
  Object.keys(DICT).forEach(function (k) {
    var sk = k.replace(/\s+/g, "");
    if (sk && !SPACELESS[sk]) SPACELESS[sk] = DICT[k];
  });

  /* 数字 + 量词（"342 张" / "0 个" / "12 帧"）是拼出来的，字典永远对不上。
     这类按"数字后面的量词"整体替换，一条规则覆盖全站的计数文案。 */
  var UNITS = { "张": "images", "个": "items", "帧": "frames", "秒": "s",
                "分钟": "min", "小时": "h", "万": "0k" };
  function transUnits(t) {
    return t.replace(/(\d[\d,.]*)\s*(张|个|帧|秒|分钟|小时)/g, function (_, n, u) {
      return n + " " + (UNITS[u] || u);
    });
  }

  function translateText(lang, rootEl) {
    var walker = document.createTreeWalker(rootEl || document.body, NodeFilter.SHOW_TEXT, null, false);
    var n;
    while ((n = walker.nextNode())) {
      var raw = n.nodeValue;
      if (raw == null) continue;
      /* 语言切换器这类控件必须原样显示（"中文" 永远是 "中文"），
         带 data-i18n-skip 或位于 #wLang 内的节点不参与翻译 */
      var host = n.parentElement;
      if (host && host.closest && host.closest("#wLang,[data-i18n-skip]")) continue;
      var stored = orig.get(n);

      if (lang !== "en") {
        /* 还原时必须用"有没有存过原文"判断，不能看当前文本含不含中文 ——
           翻译成英文之后节点里已经没有汉字了，用 hasCJK 过滤会永远跳过它，
           于是切回中文时什么都没恢复（这正是"能切英文、切不回中文"的原因）。*/
        if (stored !== undefined && stored !== raw) n.nodeValue = stored;
        continue;
      }

      if (!hasCJK(raw)) continue;
      if (stored === undefined) orig.set(n, raw);
      /* 多行写的说明在文本节点里带 \n 和缩进，直接按 raw.trim() 匹配永远对不上 ——
         先把连续空白压成一个空格再查。 */
      var hit = lookup(raw);
      var one = raw.trim().replace(/\s+/g, " ");
      if (hit) {
        var lead = raw.match(/^\s*/)[0];
        var trail = raw.match(/\s*$/)[0];
        n.nodeValue = lead + hit + trail;
      }
    }
  }

  function translateAttrs(lang) {
    /* input 的 value 不算文本节点 —— 路径框里的占位文案就是 value，必须单独处理 */
    document.querySelectorAll("input[value]").forEach(function (el) {
      var cur = el.value;
      if (!cur) return;
      if (!el.dataset.origValue && hasCJK(cur)) el.dataset.origValue = cur;
      if (lang === "en") {
        var hit = lookup(cur);
        if (hit) el.value = hit;
      } else if (el.dataset.origValue) {
        el.value = el.dataset.origValue;
      }
    });

    document.querySelectorAll("[title],[placeholder]").forEach(function (el) {
      var rec = attrOrig.get(el) || {};
      ["title", "placeholder"].forEach(function (a) {
        var cur = el.getAttribute(a);
        if (cur == null) return;
        if (rec[a] == null) rec[a] = cur;
        if (lang === "en") {
          var hit = lookup(cur);
          if (hit) el.setAttribute(a, hit);
        } else {
          el.setAttribute(a, rec[a]);
        }
      });
      attrOrig.set(el, rec);
    });
  }

  function apply(lang2) {
    lang = (lang2 === "en") ? "en" : "zh";
    document.documentElement.setAttribute("lang", lang === "en" ? "en" : "zh-CN");
    translateText(lang);
    translateAttrs(lang);
    if (lang === "en") watchDynamic();
    try { window.localStorage.setItem("dfl-lang", lang); } catch (e) {}
    /* 遮罩编辑器是 iframe，独立文档，只能靠消息把语言推过去 */
    var mk = document.getElementById("mkFrame");
    if (mk) { try { mk.contentWindow.postMessage({ dflLang: lang }, "*"); } catch (e) {} }
    return lang;
  }

  Object.assign(DICT, {
    "把一张脸，训练成能换到任何视频里的模型。": "Train one face into a model you can swap into any video.",
    "简洁的交互界面": "A clean interface",
    "所有流程都在一个窗口里完成，不用记命令。": "The whole pipeline lives in one window, no commands to memorise.",
    "更快的训练": "Faster training",
    "预览与 loss 实时流出，不用等一轮跑完。": "Live preview and loss, without waiting for a full run.",
    "更自然的合成": "More natural merging",
    "遮罩、色域、角度逐帧校正，边缘不糊。": "Mask, colour and angle corrected per frame.",
    "更好的数据处理": "Better data handling",
    "张数、对齐质量、角度分布一目了然。": "Face counts, alignment quality and angle spread at a glance.",
    "最快的人脸提取": "Fastest face extraction",
    "RetinaFace 与 TinyMog 双检测器，批量对齐。": "RetinaFace and TinyMog extractors, batched alignment.",
    "更多实用工具": "More useful tools",
    "遮罩绘制、色域迁移、角度分析、B 站下载，都在同一个侧边栏。": "Mask painting, colour transfer, angle analysis and Bilibili download, all in one sidebar.",
    "二维码": "QR code",
    "用 B 站 App 扫码登录": "Sign in with the Bilibili app",
    "登录后可以下载高码率素材，主页也会记住你的名字。": "Sign in to fetch high-bitrate sources and have the home page remember you.",
    "模拟扫码登录": "Simulate scan",
    "跳过，先看看": "Skip for now"
  });


  /* 全站补译（2026-10-22）：把界面上所有残留中文补齐 */
  Object.assign(DICT,   {
    "退出": "Sign out",
    "累计迭代": "Total iterations",
    "已对齐人脸": "Aligned faces",
    "导出 DFM": "Exported DFM",
    "数据集": "Datasets",
    "打开": "Open",
    "管理": "Manage",
    "最近活动": "Recent activity",
    "帧": "frame",
    "正在处理": "Processing",
    "准备中…": "Preparing…",
    "未扫描": "Not scanned",
    "模式": "Mode",
    "按清晰度阈值挑出糊片": "Drop blurry frames by a sharpness threshold",
    "等待扫描": "Waiting for scan",
    "越清晰排越前": "Sharper first",
    "用训练好的遮罩模型推理": "Run the trained mask model",
    "最近 2500 iter": "last 2500 iter",
    "按 UP 主 UID 拉取视频列表，勾选后批量下载成训练素材。": "Fetch a creator's video list by UID, tick the ones you want and batch-download them as source material.",
    "用户搜索": "Creator lookup",
    "未查询": "Not queried",
    "UP 主 UID": "Creator UID",
    "获取视频列表": "Fetch video list",
    "下载设置": "Download settings",
    "Cookie 有效至 2027-03": "Cookie valid until 2027-03",
    "保存路径": "Save to",
    "画质": "Quality",
    "最高": "Best",
    "下载线程": "Threads",
    "视频列表": "Videos",
    "已选": "Selected",
    "下载选中": "Download selected",
    "标题": "Title",
    "BV 号": "BV id",
    "时长": "Length",
    "合作": "Collab",
    "暂无视频数据，请先搜索 UID": "No videos yet — look up a UID first",
    "下载中": "Downloading",
    "空闲": "Idle",
    "暂停": "Pause",
    "终止": "Stop",
    "B 站下载的实时队列，离开这页也会继续跑。": "Live Bilibili download queue — keeps running if you leave.",
    "队列": "Queue",
    "当前没有任务": "No tasks right now",
    "杜比视界 / HDR 先转成普通色域再做提取。4.1 不再内置 HDR 提取。": "Convert Dolby Vision / HDR to a standard gamut before extraction. 4.1 no longer bundles HDR extraction.",
    "源视频": "Source video",
    "与源文件同目录，后缀": "Same folder as the source, suffix",
    "编码": "Codec",
    "开始转换": "Start conversion",
    "基于 FFmpeg": "Powered by FFmpeg",
    "把对齐后人脸的偏航 / 俯仰画成图，看数据集的角度分布是否均衡。": "Plot yaw / pitch of aligned faces to see whether the angle distribution is balanced.",
    "图表": "Chart",
    "格子图": "Grid",
    "服务端口": "Service ports",
    "分布": "Distribution",
    "偏航 yaw": "Yaw",
    "俯仰": "Pitch",
    "调试": "Debug",
    "3D 人脸编辑器": "3D face editor",
    "拖动旋转 · 点选特征点": "Drag to orbit · click a landmark",
    "特征点": "Landmarks",
    "保存": "Save",
    "重置": "Reset",
    "导出 JSON": "Export JSON",
    "通知调试": "Toast debug",
    "内容": "Content",
    "右下角气泡": "Bottom-right toast",
    "副标题": "Subtitle",
    "持续（毫秒）": "Duration (ms)",
    "类型": "Type",
    "成功": "Success",
    "信息": "Info",
    "警告": "Warning",
    "错误": "Error",
    "触发": "Fire",
    "发一条": "Send one",
    "连发 3 条": "Send 3",
    "连发 5 条": "Send 5",
    "超长文案": "Long text",
    "全部清空": "Clear all",
    "参数设置": "Parameters",
    "训练前确认参数。带 · 的是本次会话才会生效的项。": "Confirm before training. Items marked · only apply to this session.",
    "恢复默认": "Restore defaults",
    "正式训练": "Training",
    "隐藏": "Hide",
    "立即保存": "Save now",
    "停止": "Stop",
    "最近 100 均": "last 100 avg",
    "利用率": "Utilisation",
    "磁盘": "Disk",
    "学习率": "Learning rate",
    "上次保存": "Last save",
    "下次自动": "Next auto",
    "备份": "Backups",
    "预览": "Preview",
    "视频": "Video",
    "还没有导入视频": "No video imported",
    "＋ 导入视频": "＋ Import video",
    "原图": "Source",
    "检测": "Detect",
    "选择视频后显示": "Shown after a video is chosen",
    "还没有素材 —— 导入一段视频，或打开一个 DFL 项目": "No media yet — import a video, or open a DFL project",
    "打开 DFL 项目": "Open DFL project",
    "高精度 · RetinaFace": "Accurate · RetinaFace",
  "高性能 · TinyMog": "Fast · TinyMog",
  "检测器": "Detector",
    "人脸类型": "Face type",
    "新建模型时按这一项确定，建完就固定在模型里": "Decided when the model is created, then locked in",
    "检测策略": "Detect policy",
    "总是重检": "Always re-detect",
    "沿用 DFL": "Reuse DFL",
    "换脸": "Swap",
  "用模型遮罩": "Model mask",
  "遮罩来源": "Mask from",
    "遮罩模式": "Mask mode",
    "遮罩腐蚀": "Mask erode",
    "遮罩羽化": "Mask blur",
    "人脸": "Faces",
    "剪切": "Cuts",
    "人脸库": "Face DB",
    "已建库": "Built",
    "张人脸": "faces",
    "计算人脸特征": "Compute embeddings",
    "下一步": "Next",
    "还没有建立人脸库": "No face database yet",
    "导出设置": "Export settings",
    "输出 · 编码 · 性能": "Output · Codec · Performance",
    "开始导出": "Start export",
  /* —— 导出：多选模型 + 导出设置页 + 结果面板（这一轮新增的文案） —— */
  "先选一个模型": "Pick a model first",
  "选中模型": "Selected models",
  "还没选模型": "No model selected",
  "输出目录": "Output folder",
  "帧范围": "Frame range",
  "全片": "Whole video",
  "全片 · ": "Whole video · ",
  "保留 cache": "Keep cache",
  "不保留": "Discard",
  "保留": "Keep",
  /* —— 快速导出（融合流水线）：视频模式默认导出路径 —— */
  "快速导出": "Fast export",
  "六段并行 · 不建 cache · 不可续跑": "Six lanes in parallel · no cache · no resume",
  "六段同时在内存里跑：不建 <名字>_cache/，快约 2.8 倍；取消即整段重跑": "Six lanes run in memory at once: no <name>_cache/, ~2.8x faster; cancel restarts the whole thing",
  "回退六阶段分段链（切帧→切脸→换脸→遮罩→合成→导出）：每步独立产物、可续跑": "Fall back to the six-stage chain (frames → faces → swap → mask → merge → encode): separate artifacts per step, resumable",
  "并行中": "running",
  "融合流水线": "fused pipeline",
  "六段同时在内存里跑，不建 <名字>_cache/；不支持续跑（取消即整段重跑）": "Six lanes run in memory at once, no <name>_cache/; no resume (cancel restarts from scratch)",
  "快速导出不支持续跑，需整段重跑": "Fast export cannot resume — rerun the whole clip",
  "已取消（不支持续跑）": "Cancelled (no resume)",
  "快速导出（融合流水线）· 未建 cache": "Fast export (fused pipeline) · no cache written",
  "这次导出": "This export",
  "结果": "Result",
  "返回导出设置": "Back to export settings",
  "再次导出": "Export again",
  /* —— 显存不足：强制尝试（force=1）那条路 —— */
  "仍然尝试（可能 OOM）": "Try anyway (may OOM)",
  "正在尝试…": "Trying…",
  "导出未启动": "Export did not start",
  "确实不够（已回滚）": "Not enough VRAM (rolled back)",
  "确实不够，已回滚": "Not enough VRAM — rolled back",
  "导出完成": "Export finished",
  "cache 已清理": "cache cleaned up",
  "已取消": "Cancelled",
  "已完成的阶段留着，下次从这里接着跑": "Finished stages are kept — resume here next time",
  "导出失败": "Export failed",
  "默认输出位置（只读；要改在下面「输出路径」里填）": "Default output location (read-only; use Output path below to change)",
  "默认输出位置（可编辑；也可以点右边图标选目录）": "Default output location (editable; or pick a folder with the icon on the right)",
  "起始帧（0 = 从第一帧开始）": "Start frame (0 = first frame)",
  "结束帧（留空 = 到最后一帧，即全片）": "End frame (empty = last frame, i.e. whole video)",
  "恢复成整段视频（全片）": "Reset to the whole video",
    "导出项目": "Export project",
    "导出进度": "Export progress",
    "逐帧合成到 <项目>/merged/ 再编码成片 · 可断点续跑": "Merge every frame into <project>/merged/, then encode · resumable",
    "已处理 0 / 0 帧": "Processed 0 / 0 frames",
    "失败帧": "Failed frames",
    "打开所在目录": "Open containing folder",
    "— 帧/秒": "— fps",
    "格式": "Format",
    "质量": "Quality",
    "输出路径": "Output path",
    "编码器": "Encoder",
    "解码加速": "HW decode",
    "开": "On",
    "关": "Off",
    "性能": "Performance",
    /* —— 设置页「性能」区：两个用户可调的旋钮（其余 DFL_* 不暴露，见 docs/27）—— */
    "推理精度": "Inference precision",
    "合成后端": "Merge backend",
    "自动（推荐）": "Auto (recommended)",
    "自动": "Auto",
    "自动 = 不写死档位（后端默认 bf16w）": "Auto = no fixed tier (backend default bf16w)",
    "自动 = 现在的 CPU 路径": "Auto = the current CPU path",
    "DFL_DFM_DTYPE · 只影响 .dfm 推理": "DFL_DFM_DTYPE · affects .dfm inference only",
    "DFL_COMPOSE_GPU · 合成放在哪算": "DFL_COMPOSE_GPU · where merging runs",
    "自动：交给后端定档（默认 bf16w）；fp32 只用于与 onnx 对拍，比默认慢 2.4 倍": "Auto: let the backend choose the tier (default bf16w); fp32 is only for A/B against onnx and is 2.4x slower",
    "自动：CPU 合成（默认）；gpu 走 torch CUDA，8GB 卡上 overlay 持平、seamless 更慢，所以不默认开": "Auto: CPU merging (default); gpu uses torch CUDA — on an 8GB card overlay ties and seamless gets slower, so it is off by default",
    "严格 fp32（关 TF32）：对拍用，慢 2.4 倍": "Strict fp32 (TF32 off): for A/B, 2.4x slower",
    "权重 fp32 + autocast(bf16)：精度更高的那一档": "fp32 weights + autocast(bf16): the more accurate tier",
    "权重也压 bf16：更省显存（-250MB~-1.1GB）": "Weights in bf16 too: saves 250MB~1.1GB VRAM",
    "compose_frame（OpenCV，CPU）": "compose_frame (OpenCV, CPU)",
    "compose_frame_gpu（torch CUDA）：起不来会自动回退并告警": "compose_frame_gpu (torch CUDA): falls back with a warning if it cannot start",
    "并行进程": "Workers",
    "0 = 自动": "0 = auto",
    "正在导出": "Exporting",
    "人脸检测": "Face detection",
    "封装": "Mux",
    "载入模型": "Loading model",
    "逐帧合成": "Frame merge",
    "切帧": "Extract frames",
    "切脸": "Extract faces",
    "完成": "Done",
    "夜深了": "It's late",
    "不限": "unlimited",
    "遮罩": "Mask",
    "合并": "Merged",
    "刷新": "Refresh",
    "连接中…": "Connecting…",
    "还没有预览图 —— 训练跑起来后点「刷新」": "No preview yet — refresh once training is running",
    "中午好": "Good noon",
    "GPU 利用率": "GPU usage",
    "CPU": "CPU",
    "内存": "RAM",
    "取消导出": "Cancel export",
    "隐私密码": "Privacy password",
    "密码": "Password",
    "隐藏模式会用它解锁。只存在本机浏览器里。": "Unlocks hidden mode. Stored only in this browser.",
    "Cookie 有效期至 2027-03": "Cookie valid until 2027-03",
    "4.0 是技术样机，4.1 是产品。": "4.0 was a tech demo. 4.1 is a product.",
    "后端": "Backend",
    "工作区": "Workspace",
    "正在获取…": "Fetching…",
    "刷新二维码": "Refresh QR code",
    "确认": "OK",
    "取消": "Cancel",
    "确定": "Confirm",
    "这是一段私密内容 · 只有你能打开": "This is private · only you can open it",
    "解锁": "Unlock"
  });


  /* 参数页补译 */
  Object.assign(DICT, {
  "模型选择": "Models",
  "参数设置": "Parameters",
  "训练界面": "Training",
  "遮罩绘制": "Mask editor",
  "B 站下载": "Bilibili",
  "色域迁移": "Colour transfer",
  "角度可视化": "Angle view",
  "关于": "About",
  "调试": "Debug",
  "下载中": "Downloading",
  "合成工作室": "Merge studio",
  "人脸数据库": "Face database",
  "导出设置": "Export settings",
  "导出进度": "Export progress",
  "模型架构参数": "Architecture",
  "数据集参数": "Datasets",
  "训练参数": "Training",
  "优化器参数": "Optimizer",
  "GAN 训练参数": "GAN",
  "补丁参数": "Patch",
  "数据增强参数": "Augmentation",
  "冻结层参数": "Frozen layers",
  "src 人脸集": "src faceset",
  "dst 人脸集": "dst faceset",
  "批次大小": "Batch size",
  "目标迭代数": "Target iterations",
  "自动保存间隔": "Autosave interval",
  "训练精度": "Precision",
  "梯度检查点": "Gradient checkpointing",
  "梯度裁剪": "Gradient clipping",
  "优化器放显存": "Optimizer on GPU",
  "快速生成器": "Fast generator",
  "写入预览历史": "Keep preview history",
  "预训练": "Pretrain",
  "预训练单解码器": "Pretrain single decoder",
  "崩溃阈值": "Crash threshold",
  "Inter code 分布日志": "Inter-code stats log",
  "最大备份数": "Max backups",
  "优化器": "Optimizer",
  "学习率": "Learning rate",
  "学习率策略": "LR policy",
  "余弦周期": "Cosine cycles",
  "学习率总步数": "LR total steps",
  "平台衰减系数": "Plateau factor",
  "平台耐心": "Plateau patience",
  "平台最小比例": "Plateau min ratio",
  "LR Dropout": "LR dropout",
  "PIA 周期": "PIA cycle",
  "GAN 强度": "GAN power",
  "GAN 块大小": "GAN patch size",
  "GAN 维度": "GAN dims",
  "真脸强度": "True face power",
  "面部风格强度": "Face style power",
  "背景风格强度": "Background style power",
  "旋转范围": "Rotation range",
  "缩放范围": "Scale range",
  "偏移范围": "Shift range",
  "随机扭曲": "Random warp",
  "随机 HSV 强度": "Random HSV power",
  "颜色迁移": "Colour transfer",
  "随机遮挡": "Random occluder",
  "随机噪点": "Random noise",
  "偏色算法": "Colour degrade",
  "偏色强度": "Colour power",
  "边缘增强": "Edge enhance",
  "眼睛缩放": "Eyes scale",
  "冻结编码器": "Freeze encoder",
  "冻结遮罩解码器": "Freeze mask decoder",
  "冻结 inter_AB": "Freeze inter_AB",
  "冻结 inter_B": "Freeze inter_B",
  "遮罩训练": "Masked training",
  "嘴眼优先": "Eyes/mouth priority",
  "备份间隔": "Backup interval",
  "VGG感知": "VGG perceptual",
  "嘴巴范围": "Mouth range",
  "SRC翻转": "SRC flip",
  "DST翻转": "DST flip",
  "均匀偏航": "Uniform yaw",
  "冻结中间": "Freeze inter",
  "冻结输出": "Freeze out",
  "中文": "Chinese",
  "创建后不可修改": "Fixed after creation",
  "模型名称": "Model name",
  "分辨率": "Resolution",
  "正在配置": "Configuring",
  "确认后开始训练。": "— confirm to start training.",
  "训练前确认参数。带 · 的是本次会话才会生效的项。": "Confirm before training. Items marked · apply to this session only."
});


  /* 参数说明补译 */
  Object.assign(DICT, {
  "每次训练的样本数量": "Samples per step",
  "0 表示无限训练": "0 means train indefinitely",
  "4.0 无此项，仅为 UI 占位": "Not in 4.0 — UI placeholder only",
  "省显存，略慢": "Saves VRAM, slightly slower",
  "防止梯度爆炸": "Prevents exploding gradients",
  "关掉可省显存": "Turn off to save VRAM",
  "预览图存到 _history": "Write previews into _history",
  "只练通用特征": "Train generic features only",
  "预训练时只用一个解码器": "Use a single decoder while pretraining",
  "loss 超过它视为崩溃，不覆盖备份": "Treat loss above this as a crash and keep the backup",
  "0 = 关闭，每 N 迭代输出一次": "0 = off, otherwise log every N iterations",
  "0 = 关闭": "0 = off",
  "1.0（关闭）": "1.0 (off)",
  "连续 N 轮不降才衰减": "Decay after N epochs without improvement",
  "0 = 关闭 GAN": "0 = GAN off",
  "CodeDiscriminator 真脸损失权重": "True-face loss weight for CodeDiscriminator",
  "风格迁移中面部的权重": "Face weight in style transfer",
  "风格迁移中背景的权重": "Background weight in style transfer",
  "训练参数 · 补充": "Training · extras",
  "4.0 training_config_page 同名项": "Same key as 4.0's training_config_page",
  "启用后只在遮罩区域内计算损失": "Compute loss inside the mask only",
  "对输入的 mask 外周做高斯模糊": "Gaussian blur on the mask border",
  "优先训练嘴部和眼部区域": "Prioritise mouth and eye regions",
  "每 N 次迭代自动保存一次，0 = 关闭": "Autosave every N iterations, 0 = off",
  "补丁参数 · 补充": "Patch · extras",
  "VGG16 特征 L1 损失，0~100，50 约等于与重建损失等权": "VGG16 feature L1 loss, 0–100; 50 ≈ equal weight with reconstruction",
  "数据增强 · 补充": "Augmentation · extras",
  "配合嘴眼优先，1.0 = 原始范围，0.25~2.0": "Works with eyes/mouth priority; 1.0 = original range, 0.25–2.0",
  "src 图像随机水平翻转": "Randomly flip src images horizontally",
  "dst 图像随机水平翻转": "Randomly flip dst images horizontally",
  "侧脸少的 faceset 用，让 yaw 分布均匀": "For facesets with few profiles — evens out the yaw distribution",
  "冻结层 · 补充": "Frozen layers · extras",
  "按模型架构生效": "Applies per architecture",
  "SAEHD / DFSingle / PIA 的 DF 架构 inter": "inter for the DF architecture in SAEHD / DFSingle / PIA",
  "冻结 decoder_dst，仅 DF 架构有这一支": "Freeze decoder_dst — only the DF architecture has it",
  "冻结源": "Freeze src",
  "仅 AMP 的源中间层": "src inter layer of AMP only",
  "冻结目标": "Freeze dst",
  "仅 AMP 的目标中间层": "dst inter layer of AMP only",
  "冻结瓶颈": "Freeze bottleneck",
  "仅 DeepFakeLarge 的 Bottleneck": "Bottleneck of DeepFakeLarge only",
  "冻结A遮罩": "Freeze A mask",
  "仅 DeepFakeLarge 的 src 解码器遮罩分支": "src decoder mask branch of DeepFakeLarge only",
  "冻结B遮罩": "Freeze B mask",
  "仅 DeepFakeLarge 的 dst 解码器遮罩分支": "dst decoder mask branch of DeepFakeLarge only",
  "冻结共享": "Freeze shared",
  "仅 LIAELarge 的共享瓶颈 Bottleneck_AB": "Shared Bottleneck_AB of LIAELarge only",
  "冻结瓶颈B": "Freeze bottleneck B",
  "仅 LIAELarge 的目标瓶颈 Bottleneck_B": "dst Bottleneck_B of LIAELarge only",
  "PIA · 补充": "PIA · extras",
  "仅 PIA 生效": "PIA only",
  "预训练集": "Pretrain set",
  "设备": "Device",
  "4.0 对应 --force-gpu-idxs / --cpu-only": "Maps to 4.0's --force-gpu-idxs / --cpu-only",
  "auto = 自动选卡；cpu = 纯 CPU 训练；0,1 = 指定多张卡（逗号分隔）": "auto = pick a GPU; cpu = CPU only; 0,1 = specific GPUs (comma separated)",
  "需要 select": "Needs a select",
  "预览调色": "Preview grading",
  "只影响「合并预览」第 5 列的显示，不影响训练和真正的合成": "Only affects column 5 of the merge preview — training and final merging are untouched",
  "自动更新走这个代理。留空则直连 —— 国内直连通常连不上，建议用 Steam++ 的系统代理并填这里。": "Auto-update goes through this proxy. Leave empty to connect directly — usually unreachable from mainland China; use the Steam++ system proxy and fill it in here.",
  /* 下面这句在页面上被 <a> 拆成两段（Steam++ 做成外链），逐段给译文，否则英文界面回落到中文 */
  "自动更新走这个代理。留空则直连 —— 国内直连通常连不上，建议用 ": "Auto-update goes through this proxy. Leave empty to connect directly — direct connections usually fail in mainland China; use ",
  "的系统代理并填这里。": "'s system proxy and fill it in here.",
});

  Object.assign(DICT, {
    "还没有选择文件": "No file selected",
    "还没有导入视频": "No video imported",
    "选择视频": "Choose video",
    "路径": "Path",
    "基于 FFmpeg": "Powered by FFmpeg",
    "与源文件同目录，后缀": "Same folder as the source, suffix",
    "开始转换": "Start conversion",
    "源视频": "Source video",
    "输出": "Output",
    "编码": "Codec"
  });

  /* ==========================================================================
     4.1 新增界面（新建模型面板 / 模型结构只读卡 / 续训卡 / 参数搜索）的文案。
     这些块是 JS 动态生成的，静态 html 里搜不到，只能在这里补；配合各渲染函数
     末尾的 I18N.refresh() 生效。
     ========================================================================== */
  Object.assign(DICT, {
    "搜索模型名…": "Search models…",
    "搜索参数（例如 遮罩 / batch / 学习率 / 翻转）": "Search parameters (mask / batch / lr / flip)",

    "新建模型 · 结构": "New model · Structure",
    "定完结构，点下面的「创建模型」就会开始训练": "Set the structure, then hit Create model to start training",
    "名字": "Name",
    "模型目录名，建完就固定": "Model folder name — fixed once created",
    "架构": "Architecture",
    "DF：双解码器　LIAE：双 inter":
      "DF: two decoders　LIAE: two inters",
    "子分支": "Sub-branch",
    "u = 像素归一化　d = 可学习上采样　t = 编码器多一次下采样":
      "u = pixel norm　d = learnable upsample　t = one more encoder downsample",
    "算子": "Kernel",
    "Lite 架构的卷积实现；dw5 最快且保住 5×5 感受野":
      "Conv implementation for Lite; dw5 is fastest and keeps a 5×5 receptive field",
    "分辨率": "Resolution",
    "对齐后的人脸边长，越大越吃显存": "Aligned face edge length — larger costs more VRAM",
    "编码器宽度": "Encoder width",
    "ae_dims：瓶颈层宽度，决定“能装下多少长相”":
      "ae_dims: bottleneck width — how much identity it can hold",
    "编码器维度": "Encoder dims",
    "e_dims：encoder 内部通道": "e_dims: encoder channels",
    "解码器维度": "Decoder dims",
    "d_dims：decoder 内部通道": "d_dims: decoder channels",
    "遮罩维度": "Mask dims",
    "mask：解码器里遮罩分支的通道数": "mask: channels in the decoder's mask branch",
    "脸型": "Face type",
    "训练时按哪种脸对齐裁切，改等于重做数据集":
      "Which face crop the set was aligned to — changing it means redoing the data",
    "退出新建": "Exit",
    "创建模型": "Create model",
    "启动中…": "Starting…",

    "模型结构": "Model structure",
    "创建后不可修改，要换结构请新建模型":
      "Fixed after creation — create a new model to change it",
    "改后下次开训自动转换，旧权重备份 .bak":
      "Converts on next train start; old weights backed up to .bak",
    "改 → 重采样 inter": "changes → resample inter",
    "已训练": "Trained",
    "上次训练": "last trained",
    "还没有预览图（跑一会儿就有了）": "no preview yet (it appears once training runs)",

    "半脸（只要脸，不要额头下巴）": "Half face (no forehead or chin)",
    "中全脸": "Mid-full face",
    "全脸（默认）": "Full face (default)",
    "整头（含额头和下巴，推荐）": "Whole face (forehead + chin, recommended)",
    "头肩（要脖子和肩膀）": "Head & shoulders",

    "original - 原版（5×5 稠密，与 DF 完全一致）": "original - 5×5 dense (identical to DF)",
    "dw5 - DW5×5+PW1×1 / Rep3×3（默认，最快）": "dw5 - DW5×5+PW1×1 / Rep3×3 (default, fastest)",
    "dw5+stride - 额外压缩瓶颈空间投影（参数最少）":
      "dw5+stride - compressed bottleneck projection (fewest params)",
    "3x3 - 稠密 3×3 / Rep3×3（可折叠，感受野 3×3）":
      "3x3 - dense 3×3 / Rep3×3 (foldable, 3×3 receptive field)",
    "叠加 - DW5×5+identity 可折叠（感受野 5×5）":
      "stacked - DW5×5+identity foldable (5×5 receptive field)",
    "多尺度 - DW5×5+DW3×3 双分支可折叠": "multi-scale - DW5×5+DW3×3 dual branch, foldable"
  });

  PATTERNS.push(
    [/^按你这张卡的可用显存，建议 (\d+) 分辨率 \/ batch (\d+)（训练显存约 ([\d.]+|-) GB）。显卡 (.+)$/,
      "This card: $1 / batch $2 (~$3 GB VRAM). GPU $4"],
    [/^按你这张卡的可用显存，建议 (\d+) 分辨率 \/ batch (\d+)（训练显存约 ([\d.]+|-) GB）$/,
      "This card: $1 / batch $2 (~$3 GB VRAM)"],
    [/^([\d,]+) iter · (\S+) · 权重 (\S+)$/, "$1 iter · $2 · weights $3"],
    [/^([\d,]+) iter · (\S+)$/, "$1 iter · $2"]
  );

  Object.assign(DICT, {
    "一键体检": "One-shot checkup",
    "强度": "Strength",
    "严格": "Strict",
    "标准": "Normal",
    "宽松": "Loose",
    "建议清理": "Suggested to remove",
    "清理中…": "Cleaning…",
    "扫描中…": "Scanning…",
    "总数": "Total",
    "模糊": "Blur",
    "纯色 / 空图": "Flat / empty",
    "曝光异常": "Exposure",
    "打不开": "Unreadable",
    "重复阈值": "Duplicate threshold",
    "清晰度阈值": "Sharpness threshold"
  });

  Object.assign(DICT, {
    "IQA 百分位（学习型）": "IQA percentile (learned)",
    "最差 5 张（分数 · 三维）": "Worst 5 (score · axes)"
  });

  Object.assign(DICT, {
    "姿态分布（按张数）": "Pose distribution (by count)",
    "左大": "far left", "左小": "slight left", "正面": "front",
    "右小": "slight right", "右大": "far right",
    "低头": "chin down", "平视": "level", "抬头": "chin up"
  });

  Object.assign(DICT, {
    "模型轨": "Score track",
    "关": "Off",
    "额外 5%": "+5%",
    "额外 10%": "+10%",
    "模型轨（规则之外额外）": "Score track (extra)",
    "稀缺角度救回": "Rescued by pose floor"
  });

  Object.assign(DICT, {
    "引擎编译": "Engine build",
  "引擎编译/下载": "Engine build / download",
    "全部编译": "Build all",
    "编译日志": "Build log",
    "已编译": "Ready",
    "已过期": "Stale",
    "未编译": "Not built",
    "无模型": "No model",
    "无 GPU": "No GPU",
    "编译": "Build",
    "（还没有编译任务）": "(no build yet)"
  });

  /* 全站 i18n 审计补的一批：设置页、合成器、提取器统计、若干 tooltip */
  Object.assign(DICT, {
    "4.0 值 jpg（Cache Format，JPEG 100%）": "4.0 used jpg (Cache Format, JPEG 100%)",
    /* 导出设置页重排成训练参数那套 .card + .cfgrow 之后新出现的说明文案 */
    "改模型 / 参数请回合成器": "Change models / options back in the merger",
    "随 models[] 一起发出去": "Sent along as models[]",
    "留空 = 全片": "Empty = whole clip",
    "恢复全片": "Whole clip",
    "4.0 的 Cache Format": "4.0 Cache Format",
    "NVENC 硬件编码 / x264 软件编码": "NVENC hardware / x264 software",
    "hwaccel=auto，无 GPU 自动回退软解": "hwaccel=auto — falls back to software without a GPU",
    "num_workers · 0 = 自动": "num_workers · 0 = auto",
    "成功后 <名字>_cache/ 默认会被删掉": "<name>_cache/ is deleted after a successful export",
    "默认全片。填了会随阶段请求带上 start_frame / end_frame。":
      "Whole clip by default; when set, start_frame / end_frame go with the stage request.",
    "末帧": "Last frame",
    "帧范围": "Frame range",
    "4.0 值 png（PNG 帧缓存）": "4.0 used png (PNG frame cache)",
    "留空 = 源视频名_result.mp4": "Empty = <source>_result.mp4",
    "选择输出目录": "Choose output folder",
    "NVENC 硬件编码（4.0 默认）": "NVENC hardware encoding (4.0 default)",
    "x264 软件编码": "x264 software encoding",
    "hwaccel='auto'，无 GPU 时自动回退软解": "hwaccel='auto' — falls back to software without a GPU",
    "hwaccel=''（关闭硬解）": "hwaccel='' (hardware decode off)",
    "num_workers · 0 = 自动 · 范围 0 ~ 16": "num_workers · 0 = auto · range 0 ~ 16",
    "请输入哔哩哔哩 UID（纯数字）…": "Enter a Bilibili UID (digits only)…",
    "342 个文件 · 用时 1 分 12 秒": "342 files · took 1m 12s",
    "构建": "Build",
    "帧速度": "Frame rate",
    "人脸速度": "Face rate",
    "已处理帧": "Frames done",
    "帧/秒": "fps",
    "素材": "Media",
    "还没有导入素材": "No media imported yet",
    "＋ 打开 DFL 项目": "＋ Open DFL project",
    "外观": "Appearance",
    "跟随系统": "System",
    "浅色": "Light",
    "深色": "Dark",
    "远程访问": "Remote access",
    "地址": "Address",
    "默认跟随系统；选过之后按你的来，下次启动也记住。": "Follows the system by default; once you pick one, it is remembered on next launch.",
    "开启后整个界面监听 0.0.0.0，同网段的设备（或部署在服务器上时）用浏览器直接打开。只在自己信任的网络里开。": "When on, the UI listens on 0.0.0.0 — devices on the same network (or any browser, if hosted) can open it. Only enable this on a network you trust.",
    "未设置时无法解锁隐藏模式": "Without it the hidden mode stays locked",
    "原始大小": "Original size",
    "引擎大小": "Engine size",
    "当前 0 条": "0 messages",
    "选择文件": "Choose file",
    "全选 / 取消全选": "Select all / none",
    "点一下换数据集": "Click to switch dataset",
    "点我": "Click me",
    "少一帧": "One frame less",
    "多一帧": "One frame more",
    "每 N 帧取一张（24fps 下 N 超过 120 等同于 0.2 fps 下限）": "Take one frame every N (above 120 at 24 fps it hits the 0.2 fps floor)",
    "按住左右拖动调值": "Drag left/right to change",
    "导出为 .dfm": "Export as .dfm",
    "范围 −100 ~ 100": "Range −100 ~ 100",
    "范围 0 ~ 总数-1": "Range 0 ~ count-1",
    "上一帧": "Previous frame",
    "播放 / 暂停": "Play / pause",
    "下一帧": "Next frame",
    "缩小": "Zoom out",
    "放大": "Zoom in",
    "警告 / 待处理 / 编译中": "Warning / pending / compiling",
    "错误 / 断开 / 停止": "Error / disconnected / stopped",
    "在线 / 成功 / 正常": "Online / success / normal",
    "渐变起点 / 强调": "Gradient start / emphasis",
    "渐变终点": "Gradient end",
    "滑块选中 / 高亮": "Slider active / highlight",
    "未激活的强调底": "Inactive emphasis fill",
    "链接 / 信息提示": "Link / info",
    "早上好": "Good morning",
    "上午好": "Good morning",
    "下午好": "Good afternoon",
    "晚上好": "Good evening"
  });

  /* 运行期文案 batch 6：保存提示、远程访问、杂项 */
  Object.assign(DICT, {
    "已保存 · ": "Saved · ",
    " 项即时生效": " applied immediately",
    "要重启训练才生效：": "Needs a training restart:",
    "全部立即生效": "All applied immediately",
    "已保存，但没推给训练进程": "Saved, but not pushed to the training process",
    "参数和文件里的一致": "Parameters match the file",
    "下次启动训练时生效": "Takes effect the next time training starts",
    "拿不到模型列表": "Cannot get the model list",
    "点开始训练没反应": "Clicking Start does nothing",
    "已应用 · 立即生效": "Applied · takes effect immediately",
    "改动 ": "Changed ",
    " 项，": " items, ",
    " 项要重启才生效": " need a restart",
    "全部即时生效": "All take effect immediately",
    "参数已保存": "Parameters saved",
    " · 改动 ": " · changed ",
    " 项": " items",
    "训练已启动": "Training started",
    " · 4.0 进程已拉起": " · the 4.0 process is up",
    "训练未启动": "Training did not start",
    "已启用 · 端口 ": "Enabled · port ",
    "设置失败": "Setting failed",
    "远程访问已开启": "Remote access enabled",
    "远程访问已关闭": "Remote access disabled",
    "浏览器打开 ": "Open in browser: ",
    "只在本机可用了": "now only reachable locally",
    "并发": "Concurrency",
    "并发 ": "Concurrency ",
    "硬解": "Hardware decode",
    "软解": "Software decode",
    "计算中…": "Calculating…",
    "自动选择": "Automatic",
    "未选择": "Not selected",
    "全脸": "Full face",
    " 进程": " processes",
    "自动进程": "Auto processes",
    "就绪 · ": "ready · ",
    "已提交导出 · ": "Export submitted · ",
    "帧 ": "frame ",
    "人脸 帧 ": "face frame ",
    "剪切 帧 ": "cut frame ",
    "角度 ": "angle ",
    "数据集参数 · 补充": "Dataset parameters · extras",
    "多身份人脸集目录，留空 = 用 dst 人脸集兜底": "Multi-identity face set folder; empty means fall back to the dst set",
    "有没有 train-extra 包装层": "Whether there is a train-extra wrapper layer",
    "用什么设备训练": "Which device trains the model",
    "按你这张卡的可用显存，建议 ": "Based on this card's available VRAM, recommended ",
    " 分辨率 / batch ": " resolution / batch ",
    "（训练显存约 ": "(training VRAM about "
  });

  /* 运行期文案 batch 5：训练页（参数说明、状态、显存、预览） */
  Object.assign(DICT, {
    "目标批次": "Target batch",
    "想要的等效批次；= 批次大小 × 累积次数。0 = 关闭累积": "Desired effective batch = batch size × accumulation steps. 0 disables accumulation",
    "1.0 = 关闭": "1.0 = off",
    "0.0~0.3 · 随机调整输入的 HSV，并叠加随机彩色渐变（单色/多色/彩虹，方向与纹理随机）：让模型从输入就学习更丰富的色彩，解出的人脸颜色也更丰富": "0.0–0.3 · randomises the input HSV and overlays a random colour gradient (single/multi/rainbow, random direction and texture): the model learns richer colour and decodes more varied skin tones",
    "把 src 的颜色映射到 dst 上：通过改变输入数据，让模型学习调色后的 src 图像，生成更贴合 dst 色彩的人脸": "Maps src colour onto dst: the model learns from colour-shifted src images and produces faces closer to dst tones",
    "随机遮挡输入图像的一部分、重建目标不变：让模型在信息缺失（被挡住）的情况下也能解码出人脸": "Randomly occludes part of the input while the target stays the same: the model learns to decode faces from incomplete data",
    "给输入图像随机加噪声、重建目标不变：让模型在噪点严重时也能解码出清晰的人脸": "Adds random noise to the input while the target stays the same: the model stays clean under noise",
    "对输入图像随机偏色、重建目标不变：让模型无论输入什么颜色的人脸，都只解码出正常颜色的人脸": "Randomly shifts input colour while the target stays the same: the model always decodes normal skin tones",
    "应用参数": "Apply parameters",
    "热": "live",
    "训练中改这一项会立即生效": "Changes to this take effect immediately during training",
    "混乱": "messy",
    "编辑框但打不了字": "the input box cannot be typed into",
    "文件选择器还没接": "the file picker is not wired yet",
    "开关拨不动": "the toggle does not move",
    "正在配置 ": "Configuring ",
    "，确认后开始训练。": " — confirm to start training.",
    "训练前确认参数。": "Check the parameters before training.",
    "当前 iter ": "Current iter ",
    " · 已读入 ": " · loaded ",
    " 项真实参数": " real parameters",
    "请求失败": "Request failed",
    "操作失败": "Action failed",
    "已继续": "Resumed",
    "保存中…": "Saving…",
    "已请求保存": "Save requested",
    "停止训练？": "Stop training?",
    "会先让训练进程保存再退出，可能要等十几秒。": "The training process saves first, then exits — this can take a dozen seconds.",
    "停止训练": "Stop training",
    "停止中…": "Stopping…",
    "训练已停止": "Training stopped",
    "连接中": "Connecting",
    "已停止": "Stopped",
    "正在停止": "Stopping",
    "加载中": "Loading",
    "2M 参数": "2M params",
    " / 显卡 ": " / GPU ",
    "启动中": "Starting",
    "显存不足": "Out of VRAM",
    "显存不足，训练已停止": "Out of VRAM — training stopped",
    "测速中…": "Measuring speed…",
    "未在训练": "Not training",
    "最近 ": "Last ",
    " iter（实时）": " iter (live)",
    "已跑 ": "Elapsed ",
    "约 ": "about ",
    " 剩余": " left",
    "显存 ": "VRAM ",
    "模型 ": "Model ",
    "刚刚": "just now",
    " iter（约）": " iter (approx.)",
    " 份": " copies",
    "4.0 进程正在起来，模型加载要一会儿": "The 4.0 process is starting; loading the model takes a moment",
    "正在停止…": "Stopping…",
    "等它保存完再退出": "waiting for it to save before exiting",
    "正在保存…": "Saving…",
    "下一个迭代后落盘": "written after the next iteration",
    "加载模型…": "Loading model…",
    "已等 ": "waited ",
    "s 前": "s ago",
    "m 前": "m ago",
    "等新图…": "waiting for a new frame…",
    "预览还没准备好": "Preview is not ready yet",
    "4.0 通常几十秒后才有第一张": "the first frame usually arrives within tens of seconds",
    "没拿到新图": "No new frame",
    "训练那边还没出下一张，稍后再点一次": "training has not produced the next frame yet — try again shortly",
    "通知": "Notifications",
    "当前 ": "Current ",
    " 条": " items",
    "隐藏模式密码已更新": "Hidden-mode password updated",
    "密码已清空": "Password cleared",
    "还没选中模型": "No model selected",
    "没有改动": "No changes",
    "参数还是原来的值": "parameters are unchanged"
  });

  /* 运行期文案 batch 4：拼接片段的翻译（前后空格必须保留，否则英文会粘成一串） */
  Object.assign(DICT, {
    "共 ": "total ",
    " 线程 · ": " threads · ",
    " 张/秒": " images/s",
    " · 剩 ": " · left ",
    " 秒": " s",
    " 张，命中 ": " images, matched ",
    " 张": " images",
    "已重排 ": "Reordered ",
    "已按「": "Re-sorted by “",
    "」重排 ": "” — ",
    "身份": "Identity",
    "重复": "Duplicates",
    "已移走 ": "Moved ",
    " 张失败": " images failed",
    "并入 ": "merged ",
    " 张 · 重名改名 ": " images · renamed ",
    " 张 · 删除空目录 ": " images · empty dirs removed ",
    " 个": " dirs",
    "合并 ": "Merged ",
    " 张，清理 ": " images, cleaned ",
    " 个空目录": " empty dirs",
    "已读取 ": "Read ",
    " 张 · 命中 ": " images · matched ",
    " 张没有元数据的脸，用 2D106 重新检测了关键点": " faces without metadata had 2D106 landmarks re-detected",
    " 张缺有效 landmarks": " images lack valid landmarks",
    " · 例：": " · e.g. ",
    "（都在 _by_id/ 下）": "(all under _by_id/)",
    " 张已分到 _by_id/ 下的 ": " images sorted into ",
    " 个目录": " folders under _by_id/",
    "分成 ": "Split into ",
    " 组，移走 ": " groups, moved ",
    " 主体 ": "Main ",
    " 张 · 其他身份 ": " images · other identities ",
    " 张已移出 · ": " images moved out · ",
    " 簇": " clusters",
    " · 噪声 ": " · noise ",
    " 张，没有命中 · ": " images, no match · ",
    "扫描完成 · 命中 ": "Scan finished · matched ",
    " 张，正在移走…": " images, moving…",
    " 小时 ": " h ",
    " 张人脸": " faces",
    " 个文件": " files",
    "正在提取人脸特征并聚类…（这一步要跑引擎进程，通常 5~10 秒）": "Extracting and clustering face features… (runs the engine process, usually 5–10 s)",
    /* 素材 / 抽帧 进度 */
    "http://127.0.0.1:8001 · 已在浏览器打开": "http://127.0.0.1:8001 · opened in your browser",
    " 帧 · ": " frames · ",
    " 帧": " frames",
    " 张 · ": " images · ",
    " 张带 landmark": " images with landmarks",
    " 张对齐脸": " aligned faces",
    "每隔 ": "Every ",
    " 帧检测一次，稍等…": " frame(s) is analysed, hold on…",
    " 个采样点 · ": " sample points · ",
    " 处有脸 · 用时 ": " with a face · took ",
    /* B 站下载 */
    "获取中…": "Fetching…",
    "视频 ": "Video ",
    "第 ": "Batch ",
    " 批 · 已取 ": " · fetched ",
    "获取完成": "Fetch finished",
    " · 共 ": " · total ",
    " 个视频 · ": " videos · ",
    " 批": " batches",
    "下载完成": "Download finished",
    "全部 ": "All ",
    " 个视频已下载": " videos downloaded",
    "继续": "Continue",
    "终止下载": "Stop downloading",
    "会清空当前队列，已下载的文件保留。": "This clears the queue; already downloaded files are kept.",
    "UID 不合法": "Invalid UID",
    "请输入纯数字的 UP 主 UID": "Enter the uploader UID as digits only",
    "开始下载": "Start download",
    "已选 ": "Selected ",
    /* 任务列表 / 模型卡 */
    " 个在排队": " queued",
    " 个进行中 / 共 ": " running / ",
    " 个已完成": " done",
    "个模型": "models",
    "个已导出 DFM": "exported DFMs",
    ".dfm 已生成": " .dfm created",
    "会移除 ": "Removes ",
    " 的全部权重与配置，无法恢复。": " — all weights and config, cannot be undone."
  });

  /* 运行期文案 batch 3/3：B 站登录、首页卡片、任务列表、时间单位 */
  Object.assign(DICT, {
    "还没有设置密码，去「设置 → 隐私密码」里设一个": "No password set yet — go to Settings → Privacy password",
    "密码不对": "Wrong password",
    "用户": "User",
    "正在向 B 站申请二维码…": "Requesting a QR code from Bilibili…",
    "生成失败": "Generation failed",
    "点这里重试": "Click here to retry",
    "无法获取二维码：": "Cannot get a QR code: ",
    "登录成功，欢迎 ": "Signed in, welcome ",
    "登录成功": "Signed in",
    "欢迎，": "Welcome, ",
    "已过期 · 点这里刷新": "Expired · click here to refresh",
    "二维码已过期": "The QR code expired",
    "等待扫码…": "Waiting for scan…",
    "退出登录？": "Sign out?",
    "会清除本机的 B 站授权，下次使用需要重新扫码。训练和数据都不受影响。": "This clears the local Bilibili authorisation; you will need to scan again next time. Training and data are unaffected.",
    "已退出登录": "Signed out",
    "B 站授权已清除": "Bilibili authorisation cleared",
    " 分钟前": " min ago",
    " 小时前": " h ago",
    " 天前": " d ago",
    "先导入一份人脸集": "Import a face set first",
    "src 与 dst 都还是空的。提取器可以从视频或图片里裁出对齐后的人脸。": "src and dst are both empty. The extractor cuts aligned faces out of videos or images.",
    "打开提取器": "Open the extractor",
    "创建第一个模型": "Create your first model",
    "数据集已就绪（src ": "Dataset ready (src ",
    "），接下来建模型开始训练。": ") — create a model and start training.",
    "继续训练 ": "Resume training ",
    "停在 iter ": "stopped at iter ",
    "，上次训练于 ": ", last trained ",
    "未知": "Unknown",
    "还没有模型": "No models yet",
    "个模型": "models",
    "个已导出 DFM": "exported DFMs",
    "个进行中 / 共 ": " running / ",
    "个已完成": " done",
    "任务": "Jobs",
    "还有 ": "Another ",
    "个在排队": "queued",
    "已完成 ": "Done ",
    "下载选中（": "Download selected (",
    "是": "Yes",
    "否": "No",
    "转换": "Convert",
    "导出": "Export",
    "删除": "Delete",
    "参数": "Parameters",
    "模型": "Models",
    "切换语言": "Switch language",
    "无预览": "No preview",
    "暂无 loss 记录": "No loss recorded yet",
    "正在加载显卡信息…": "Loading GPU info…",
    "正在读取工作区…": "Reading workspace…",
    "个文件": "files",
    "张人脸": "faces",
    "剩 ": "left ",
    "分": "min",
    "正在提取…": "Extracting…",
    "正在中断…": "Stopping…"
  });

  /* 运行期文案 batch 2/3：抽帧 / 合成 / 导出 / 合成器 */
  Object.assign(DICT, {
    "抽帧": "Frame extraction",
    "人脸对齐": "Face alignment",
    "处理完成": "Finished",
    "返回": "Back",
    "已离开运行页": "Left the run page",
    "扫描/移动会在后台继续完成": "scanning and moving continue in the background",
    "正在中断…": "Stopping…",
    "正在提取…": "Extracting…",
    "缺少输入": "Missing input",
    "先在「输入」里填一个视频文件，或把文件拖进框里": "Put a video file in “Input”, or drop it into the box",
    "开始抽帧": "Start frame extraction",
    "启动后在浏览器里打开工作台，模型在网页里再选": "Open the workbench in your browser after start; pick the model there",
    "端口 8001": "Port 8001",
    "已经在训练": "Already training",
    "导出中…": "Exporting…",
    " · 要加载模型，几分钟": " · loads the model, takes a few minutes",
    "导出完成": "Export finished",
    "导出失败": "Export failed",
    "删除模型": "Delete model",
    "删除失败": "Delete failed",
    "已删除": "Deleted",
    "好": "OK",
    "取不到成片": "No rendered video found",
    "成片预览": "Rendered preview",
    "还没有成片 —— 先导出一次": "Nothing rendered yet — export once first",
    "打开视频": "Open video",
    "打开失败": "Open failed",
    "未知错误": "Unknown error",
    "已打开项目": "Project opened",
    "已打开": "Opened",
    "打开项目": "Open project",
    "网页版拿不到本地路径": "The web build cannot access local paths",
    "选择 DFL 项目目录（data_dst）": "Choose a DFL project folder (data_dst)",
    "读不了这个目录": "Cannot read this folder",
    "素材已就绪": "Sources ready",
    "正在准备": "Preparing",
    "等这一段处理完再来": "Wait until this pass finishes",
    "抽帧…": "Extracting frames…",
    "准备素材": "Prepare sources",
    " · 抽帧 + 对齐": " · frames + alignment",
    "准备失败：": "Preparation failed: ",
    "准备失败": "Preparation failed",
    "先打开视频": "Open a video first",
    "分析需要先选一个视频": "Analysis needs a video selected first",
    "开始分析": "Start analysis",
    "分析失败": "Analysis failed",
    "分析完成": "Analysis finished",
    "检测失败": "Detection failed",
    "还没有素材": "No sources yet",
    "先导入一段视频（会自动抽帧 + 对齐）": "Import a video first (frames and alignment are automatic)",
    "剩余 ": "Remaining ",
    "正在取消": "Cancelling",
    "取消失败": "Cancel failed",
    "等它退出，几秒": "waiting for it to exit, a few seconds",
    "没有素材": "No sources",
    "先在工作台导入一段视频 —— 会自动抽帧 + 对齐": "Import a video in the workbench first — frames and alignment are automatic",
    "正在合成": "Merging",
    "上一次还没结束": "The previous run has not finished",
    "已开始合成": "Merge started",
    "合成未启动": "Merge did not start",
    "导入视频": "Import video",
    "网页版拿不到本地路径，请把视频放进工作区": "The web build cannot access local paths — put the video in the workspace",
    "选择视频所在目录": "Choose the folder containing the video",
    "这个目录里没有视频": "No video in this folder",
    "没有找到视频": "No video found",
    "导出中": "Exporting",
    " → .dfm（要加载模型，可能几分钟）": " → .dfm (loads the model, may take a few minutes)",
    " 已生成 .dfm": " .dfm created",
    "看控制台日志": "Check the console log",
    "合成中…": "Merging…",
    "合成完成": "Merge finished",
    "合成失败": "Merge failed",
    "输出 ": "Output ",
    "不存在": "does not exist",
    "数据集已更换": "Dataset switched",
    "路径已填入": "Path filled in",
    "网页版拿不到本地路径，请直接填写或拖入文件夹": "The web build cannot access local paths — type it or drop a folder",
    "选择数据集目录": "Choose a dataset folder",
    "无法读取路径": "Cannot read the path",
    "请把文件夹从资源管理器拖进来": "Drag the folder in from Explorer",
    "已重置": "Reset",
    "回到内置坐标": "Back to built-in coordinates",
    "服务端拒绝": "Rejected by the server",
    "已保存": "Saved",
    "隐藏模式的脸已更新": "Hidden-mode faces updated",
    "保存失败": "Save failed",
    "已复制": "Copied",
    "68 点坐标在剪贴板里": "68-point coordinates are on the clipboard"
  });

  /* 运行期文案 batch 1/3：toast、确认框、空状态（都是 JS 拼出来、只有操作时才出现的） */
  Object.assign(DICT, {
    "点了没反应": "Nothing happened",
    "这一节的后端还没接": "This section is not wired to the backend yet",
    "应用遮罩中…": "Applying mask…",
    "正在应用遮罩": "Applying mask",
    "启动失败": "Failed to start",
    "应用遮罩已开始": "Mask application started",
    "应用遮罩失败": "Mask application failed",
    "运行中…": "Running…",
    "等待开始": "Waiting to start",
    "应用中…": "Applying…",
    "应用遮罩完成": "Mask application finished",
    "已完成": "Done",
    "开始扫描": "Scan started",
    " · 正在统计…": " · counting…",
    "正在扫描清晰度": "Scanning sharpness",
    "正在查找重复图": "Looking for duplicates",
    "正在检测错脸": "Detecting wrong faces",
    "正在聚类人脸身份": "Clustering identities",
    "扫描完成": "Scan finished",
    "扫描失败": "Scan failed",
    "开始排序": "Sort started",
    " · 正在处理…": " · working…",
    "正在排序": "Sorting",
    "排序完成": "Sort finished",
    "排序失败": "Sort failed",
    "正在统计清晰度": "Measuring sharpness",
    "正在计算哈希": "Computing hashes",
    "特征提取中": "Extracting features",
    "正在聚类": "Clustering",
    "按特征分组…": "Grouping by feature…",
    "计算清晰度…": "Computing sharpness…",
    "计算感知哈希…": "Computing perceptual hashes…",
    "提取 ArcFace 特征…": "Extracting ArcFace features…",
    "失败：": "Failed: ",
    "处理失败": "Processing failed",
    "移动到 _trash…": "Moving to _trash…",
    "张已移入 _trash": "images moved to _trash",
    "部分未移走": "some could not be moved",
    "在 _trash 里": "in _trash",
    "移动失败": "Move failed",
    "正在合并子文件夹": "Merging subfolders",
    "把子目录里的图搬回根目录…": "Moving images from subfolders back to root…",
    "张已并回根目录": "images merged into root",
    "合并完成": "Merge finished",
    "合并失败": "Merge failed",
    "正在统计…": "Counting…",
    " · 扫描中": " · scanning",
    "正在读取 68 点并分类…": "Reading 68-point landmarks and classifying…",
    "正在统计数据集…": "Counting the dataset…",
    "已现场补点": "landmarks re-detected",
    "部分图片未参与错脸判定": "Some images were skipped in wrong-face detection",
    "已按身份分文件夹": "Sorted into per-identity folders",
    "没有可分的组": "No groups to split",
    "身份聚类完成": "Identity clustering finished",
    "没有需要处理的图片": "No images needed processing",
    "扫描完成 · 没有命中": "Scan finished · nothing matched",
    "选择数据集": "Choose a dataset",
    "文件选择器还没接 · 也可以直接把文件夹拖到这个框里": "File picker not wired yet · you can also drop a folder into this box",
    "模糊 · 身份 · 重复 · 错脸 · 合并": "Blur · Identity · Duplicates · Wrong face · Merge",
    "ArcFace 特征向量聚类，同一组≈同一个人（顺带清掉打不开的文件）": "ArcFace embedding clustering — same group, same person (unreadable files removed too)",
    "感知哈希(phash)检测高度相似，剔除重复帧（顺带清掉打不开的文件）": "pHash finds near-identical frames and drops duplicates (unreadable files removed too)",
    "68 点几何分类判错检（需要数据集用 2D106 真点重提过）": "Flags bad detections by 68-point geometry (needs 2D106 landmarks in the dataset)",
    "原序": "Original order",
    "感知哈希": "Perceptual hash",
    "越清晰排越前（blur）": "Sharpest first (blur)",
    "按偏航角从小到大（pose/yaw）": "By yaw, smallest first",
    "恢复原始文件顺序（reset）": "Restore original file order",
    "按感知哈希相近度排序（phash）": "Sort by perceptual-hash similarity",
    "按直方图相似度排序（histogram）": "Sort by histogram similarity",
    "邻域半径": "Neighbour radius",
    "瞬间": "Instant",
    "卡片已经白了、字还是旧的浅灰": "the card turns white while the text is still in the old light grey",
    "点太快把画面卡成一整块遮罩": "clicking too fast turns the preview into one solid mask",
    "这次没动画": "no animation this time"
  });

  /* 全盘补译（扫 index.html 文本节点 + app.js 渲染字面量得出的缺口） */
  Object.assign(DICT, {
    "退出登录": "Sign out",
    "你好": "Hello",
    "正在读取工作区…": "Reading workspace…",
    "TinyMog 速度优先 · Retina 质量优先": "TinyMog favours speed · Retina favours quality",
    "源视频旋转角度": "Source rotation",
    "每 N 帧取一张": "One frame every N",
    "正在提取人脸": "Extracting faces",
    "中断提取": "Stop extraction",
    "已处理": "Processed",
    "速度": "Speed",
    "已用": "Elapsed",
    "秒": "s",
    "剩余": "Remaining",
    "中断": "Stop",
    "模型转换": "Model conversion",
    "失败": "Failed",
    "加载模块": "Load module",
    "转换模型": "Convert model",
    "尚未加载数据": "No data loaded",
    "训练失败": "Training failed",
    "剩余 —": "Remaining —",
    "未登录": "Not signed in",
    "登录后可下载 1080P / 会员清晰度": "Sign in to download 1080P / member quality",
    "去登录": "Sign in",
    "未启用": "Not enabled",
    /* 数据处理页的模式行与参数行（都是 JS 渲染的，之前完全没翻） */
    "模式": "Mode",
    "邻居半径": "Neighbour radius",
    "最小样本": "Min samples",
    "相似度阈值": "Similarity threshold",
    "判定阈值": "Decision threshold",
    "最差 %（0=按阈值）": "Worst % (0 = by threshold)",
    "遮罩类型": "Mask type",
    "遮罩尺寸": "Mask size",
    "开始处理": "Start",
    "还没有导出过 DFM": "No DFM exported yet",
    "停止处理": "Stop",
    "正在处理…": "Working…"
  });

  /* 数据处理页：模式名与说明（原来只有中文） */
  Object.assign(DICT, {
    "人脸身份": "Identity",
    "应用遮罩": "Apply mask",
    "按特征向量聚类，同一组副本相同一张脸（顺带清掉打不开的文件）": "Cluster faces by ArcFace embedding — same group, same person (unreadable files removed too)",
    "高频/低频能量比 E(b0)/E(b2) 判清晰度，按分位淘汰最差一批（顺带清掉打不开的文件）": "Blur score from the high/low frequency energy ratio E(b0)/E(b2); worst percentile is dropped (unreadable files too)",
    "感知哈希(pHash)检测高度相似，剔除重复帧（顺带清掉打不开的文件）": "pHash detects near-identical frames and drops the duplicates (unreadable files too)",
    "68 点几何分类判错检（需要数据集里 2D106 真点重提过）": "Flags bad detections using 68-point geometry (requires 2D106 landmarks in the dataset)",
    "把所有子目录（含多层）里的图片搬回根目录，清掉空出来的文件夹；跳过 _trash 和隐藏目录": "Flatten every subfolder (any depth) into the root and remove the emptied folders; skips _trash and hidden dirs"
  });

  /* 登录页扫码卡的文案 */
  Object.assign(DICT, {
    "使用": "Scan with",
    "APP 扫码授权登录": "the Bilibili app",
    "用手机 B 站 App 扫码，扫完在手机上确认。": "Scan the code with the Bilibili app on your phone, then confirm there.",
    "等待扫码": "Waiting for scan",
    "已扫码，请在手机上确认": "Scanned — confirm on your phone"
  });

  /* 权重包（设置页）+ 错脸检测能力门控（缺模型时置灰，点了只说怎么装） */
  Object.assign(DICT, {
    "权重包": "Weight packs",
    "未检测": "Not checked",
    "未知": "Unknown",
    "已装": "Installed",
    "齐全": "All installed",
    "重新检测": "Check again",
    "镜像": "Mirror",
    "正在读取权重清单…": "Reading the weight list…",
    "https://你的镜像/weights（留空则只用本地已有的）": "https://your-mirror/weights (empty = local files only)",
    "错脸（未安装）": "Errface (not installed)",
    "错脸检测未安装": "Errface check is not installed",
    "错脸检测未安装 · 见右下角提示": "Errface check is not installed — see the notice",
    "缺 errface_xgb.ubj": "errface_xgb.ubj is missing",
    "准备中…": "Preparing…",
    "读不到权重清单：": "Cannot read the weight list: ",
    "清单里没有功能包": "The list declares no packs",
    "读不到下载进度": "Cannot read download progress",
    "下载完成，重新检测…": "Download finished — re-checking…",
    "下载没能启动：": "The download could not start: ",
    "下载失败：": "Download failed: "
  });

  /* ---------- 动态渲染的补翻 ----------
     问题：i18n 只在切换语言那一刻扫一遍 DOM。之后由 JS 渲染出来的内容
     （数据处理页的模式行、下拉选项、列表项……）都是新建节点，永远保持中文。
     解决：语言是 en 时挂一个 MutationObserver，凡是有新节点进 DOM，
     就在那棵子树里补跑一遍同样的翻译。只监听 childList，
     改文本本身不会触发，不会自激。 */
  function translateNode(node) {
    if (!node) return;
    if (node.nodeType === 3) {
      var raw = node.nodeValue;
      if (raw == null || !hasCJK(raw)) return;
      var hostEl = node.parentElement;
      if (hostEl && hostEl.closest && hostEl.closest("#wLang,[data-i18n-skip]")) return;
      if (orig.get(node) === undefined) orig.set(node, raw);
      var hit = lookup(raw);
      if (hit) {
        var lead = raw.match(/^\s*/)[0];
        var trail = raw.match(/\s*$/)[0];
        node.nodeValue = lead + hit + trail;
      }
      return;
    }
    if (node.nodeType !== 1) return;
    if (node.closest && node.closest("#wLang,[data-i18n-skip]")) return;
    translateText(lang, node);
    translateAttrs(lang);
  }

  var mo = null;
  function watchDynamic() {
    if (mo || typeof MutationObserver !== "function" || !document.body) return;
    mo = new MutationObserver(function (muts) {
      if (lang !== "en") return;
      for (var i = 0; i < muts.length; i++) {
        var added = muts[i].addedNodes;
        for (var j = 0; j < added.length; j++) translateNode(added[j]);
      }
    });
    mo.observe(document.body, { childList: true, subtree: true });
  }

  /* 参数页顶部的 TF 时代 dat 迁移提示（js/legacy_notice.js）。
     带数字的副行不在这里 —— 那种整句对不上字典，留给中文原文。 */
  Object.assign(DICT, {
  "该 dat 来自 TF 版本，需用 app/tools/migrate/import_legacy_dat.py --convert 转换权重":
    "This dat is from the TF build — convert the weights with app/tools/migrate/import_legacy_dat.py --convert",
  "这份 dat 是 4.1 格式，但目录里的权重还是 TF 的 *.npy，需用 app/tools/migrate/import_legacy_dat.py --convert 转换权重":
    "The dat is 4.1 format, but the weights are still TF *.npy — convert them with app/tools/migrate/import_legacy_dat.py --convert",
  "这份 dat 来自 TF 版本，参数已自动迁移": "This dat is from the TF build — parameters were migrated automatically",
  "判定依据": "Why it counts as legacy",
  "明细": "Details",
  "收起": "Hide",
  "复制": "Copy",
  "已复制": "Copied",
  "转权重：粘到 PowerShell 里跑": "Convert weights: paste into PowerShell"
  });


  /* 合成器 · 人脸数据库（face_db.js）。静态骨架、空态、回收站和弹层文案都在这里；
     运行时拼出来的「3 张」这类数字句不整句进词典，按「数词 + 单位」拆开显示。 */
  Object.assign(DICT, {
    "人脸数据库": "Face database",
    "常规导出": "Standard export",
    "项目导出": "Project export",
    "按人脸判定分组": "Group by face embedding",
    "从当前帧提取人脸": "Extract faces from current frame",
    "拖动人脸可在组间移动；点选后可批量处理": "Drag faces between groups; select them for batch actions",
    "当前帧 —": "Current frame —",
    "已选": "Selected",
    "张脸": "faces",
    /* 跨组的「全选 / 清空选择」已经删了：批量只剩组内，全选那张勾选框在组卡片头上 */
    "全选本组": "Select this group",
    "清空选择（Esc）": "Clear selection (Esc)",
    "移动到": "Move to",
    "移动": "Move",
    "移入回收站": "Move to trash",
    "未分组": "Ungrouped",
    "拖到这里移出分组": "Drop here to ungroup",
    "拖到这里，或从当前帧提取": "Drop here, or extract from the current frame",
    "拖动到此处可取消分组": "Drop here to ungroup",
    "人脸库还是空的": "The face library is empty",
    "点「从当前帧提取人脸」开始": "Start with “Extract faces from current frame”",
    "在合成器的画面上点「＋」把这张脸加进来": "Click ＋ on the composer stage to add this face",
    "已把 N 张同帧重复的脸移入回收站": "Moved N duplicate faces of the same frame to trash",
    "正在读取人脸库…": "Loading face library…",
    "人脸库读取失败": "Could not load the face library",
    "重试": "Retry",
    "回收站": "Trash",
    "全部还原": "Restore all",
    "清空": "Empty",
    "回收站是空的": "Trash is empty",
    "总脸数": "Total faces",
    "已分组": "Grouped",
    "键盘快捷键": "Keyboard shortcuts",
    "Tab 聚焦": "Tab to focus",
    "M 移动": "M to move",
    "T 回收站": "T to trash",
    "Esc 取消选择": "Esc to clear",
    "取消选择": "clear selection",
    "聚焦": "focus",
    "就绪 · JPEG · h264_nvenc · 硬解 · 自动进程": "Ready · JPEG · h264_nvenc · HW decode · auto workers",
    "负责哪张脸：点击切换 all → face 0 → face 1 → face 2": "Face assignment: click to cycle all → face 0 → face 1 → face 2",
    "继续导出": "Continue export",
    "已取消选择": "Deselected",
    "DFM 输入尺寸": "DFM input size",
    "缩略图": "Thumbnail",
    "加载失败": "Failed to load",
    "不指定（未分组）": "None (ungrouped)",
    "提取中…": "Extracting…",
    "选择提取结果": "Choose extraction results",
    "取消勾选的脸会放进回收站（可还原），不会留在组里。": "Unchecked faces go to Trash (restorable) instead of the group.",
    "加入": "Add to",
    "加入人脸库": "Add to library",
    "确认": "Confirm",
    "取消": "Cancel",
    "确定": "OK",
    "还原": "Restore",
    "彻底删除": "Delete permanently",
    "彻底删除这张人脸？": "Delete this face permanently?",
    "彻底删除 {n} 张人脸？": "Delete {n} faces permanently?",
    "文件和缩略图都会被删除，不能还原。": "The image and thumbnail will be deleted. This cannot be undone.",
    "返回会取消本次导出？": "Go back and cancel this export?",
    "已经整理的人脸组会保留；这次不会开始导出。": "Your groups stay saved; the export will not start this time.",
    "返回": "Back",
    "选择目标分组；未分组 = 从当前组移出。": "Choose a target group; Ungrouped removes it from the current group.",
    "移动人脸": "Move faces",
    "缩略图加载失败": "Thumbnail failed to load",
    "人脸记录还在，稍后刷新或重试即可": "The face record is safe; refresh or retry later",
    "人脸库加载失败": "Could not load the face library",
    "分组同步失败": "Could not sync groups",
    "移动失败": "Move failed",
    "移入回收站失败": "Could not move to trash",
    "还原失败": "Restore failed",
    "彻底删除失败": "Permanent delete failed",
    "提取失败": "Extraction failed",
    "提取结果处理失败": "Could not apply extraction results",
    "没有选中人脸": "No faces selected",
    "先点一张，或按住 Ctrl 多选": "Click one, or hold Ctrl to select more",
    "先选一张再移入回收站": "Select a face first",
    "没有当前帧": "No current frame",
    "先在合成器里打开项目或视频": "Open a project or video in the merger first",
    "没有检测到人脸": "No face detected",
    "换一帧再试，或确认这一帧真的有脸": "Try another frame, or check that this frame contains a face",
    "先选中人脸": "Select a face first",
    "点一张，或用 Tab 聚焦后按 M": "Click one, or focus it with Tab and press M",
    "点一张，或用 Tab 聚焦后按 T": "Click one, or focus it with Tab and press T",
    "没有放到分组上": "Not dropped on a group",
    "拖到组卡片或顶部「未分组」才会移动": "Drop on a group card or the Ungrouped lane to move it",
    "已经在目标分组": "Already in that group",
    "还在读取人脸库": "Still loading the face library",
    "等列表出来再继续": "Wait for the list to appear",
    "人脸库没有就绪": "Face library is not ready",
    "先处理加载错误再继续": "Resolve the loading error first",
    "还有操作在进行": "Another action is still running",
    "等当前操作完成": "Wait for it to finish",
    "没有导出动作": "No export action is wired",
    "请从合成器的导出按钮进入": "Enter from the merger's Export button",
    "还没有素材": "No source loaded",
    "先导入一段视频（会自动抽帧 + 对齐）或打开 DFL 项目": "Import a video (frames and alignment are automatic) or open a DFL project",
    "还没有项目": "No project yet",
    "人脸库还在读取": "The face library is still loading",
    "正在提取": "Extraction is running",
    "目标：": "Target: ",
    "可随时还原": "restorable at any time",
    "已移入回收站": "Moved to Trash",
    "已彻底删除": "Permanently deleted",
    "已还原": "Restored",
    "已加入": "Added",
    "已移动": "Moved",
    "已提取": "Extracted",
    "没有检测到": "No faces detected",
    "正在导出": "Exporting",
    "人脸库": "Face library",
    "先导入视频或打开 DFL 项目": "Import a video or open a DFL project first",
    "回收站操作失败": "Trash operation failed",
    "导出没有启动": "Export did not start",
    "导出未启动": "Export not started",
    "导出未启动（显存不足）": "Export not started (out of VRAM)",
    "关掉占 GPU 的程序后重试": "Close GPU-hungry apps and try again",
    "拖拽启动失败": "Could not start dragging",
    "没有项目路径": "No project path",
    "读取失败": "Load failed",
    "返回的人脸库格式不对": "The face library response has an unexpected shape",
    "还没有当前帧": "No current frame yet",
    "（已取消选择）": " (deselected)",
    "同步分组失败": "Could not sync groups"
  });

  /* 合成视图：检测框开关、每张脸的模型 chip、＋ 加进人脸库、实时预览提示。
     第 1 条「原图」上面已有（Source），这里只补新增的文案，不覆盖旧值。 */
  Object.assign(DICT, {
    "框": "Boxes",
    "显示检测框": "Show detection boxes",
    "选择模型": "Choose model",
    "不换脸": "No swap",
    "给这张脸选一个模型": "Pick a model for this face",
    "左栏还没选模型": "No model selected yet",
    "融合方式": "Blending",
    "叠加": "Overlay",
    "无缝": "Seamless",
    "正在合成…": "Composing…",
    "正在合成…（旧接口）": "Composing… (legacy endpoint)",
    "把当前人脸添加到人脸数据库": "Add this face to the face database",
    "已加入人脸数据库": "Added to the face database",
    "未指定模型": "No model specified",
    "选模型后立刻重算这一帧": "Re-composes this frame as soon as a model is picked"
  });

  /* 合成器 · 画面右上角的**整帧视图**切换（合成 / 原图 / 调试）。
     这一批和上面的「融合方式」分开记：视图不是融合方式，"合成/原图/调试" 这三个
     之前只是散落在别处（合成 = Merge、原图 = Source、调试 = Debug），这里补的是
     按钮上的 tooltip 和分组名；下拉里被拿掉的 original / raw-rgb / raw-predict /
     debug 本来就没有词条（它们一直是英文枚举值，不是界面文案），不用删。 */
  Object.assign(DICT, {
    "视图": "View",
    "正常换脸结果": "Normal merged result",
    "调试画面：叠加遮罩、边界与检测框": "Debug view — masks, boundaries and boxes overlaid",
    "融合方式（模式）": "Blending mode"
  });

  /* 导出进度页 · 生效配置抽屉（14 字段不再常驻版面，只留右下角一个文字入口 + 抽屉）。
     横幅（#mgpEffWarn）的标题带「（N 项）」是运行时拼的整句，对不上字典；这里只收
     固定文案，带数字的那句留给中文原文（和别处带数字的句子同一个口径）。
     「界面 / 推断 / 默认」是字段后面那枚来源小标签。 */
  Object.assign(DICT, {
    "查看生效配置": "View effective config",
    "当前生效（后端回显）": "Effective config (backend echo)",
    "生效配置与界面可能不一致": "Effective config may differ from the UI",
    "界面": "UI",
    "推断": "Inferred",
    "默认": "Default",
    "已取消": "Cancelled",
    "并行中": "running"
  });

  /* 导出进度页 · 流水线实况（6 列 lane + 曲线 + 光点）。
     只收**固定**文案：图里的「N 帧」「在飞 N」「12.4 帧/秒」都是运行时拼的整句，
     对不上字典（和别处带数字的句子同一个口径）；lane 名（t0 / e3 / det#0）是标识符，
     本来就不翻。列标题（切帧/切脸/换脸/遮罩/合成/缓存帧）上面已经有词条，复用
     ——「缓存帧」是这一轮从「导出」改过来的名字（后端内部仍叫 encode）。 */
  Object.assign(DICT, {
    "流水线": "Pipeline",
    "六段并行 · 每格一条 lane": "Six lanes in parallel · one lane per cell",
    "六段全部完成": "All six stages done",
    /* 最后一列改名：后端内部仍叫 encode，界面叫「缓存帧」（英文留 cache） */
    "缓存帧": "Cache",
    /* 六列之后那格水位杯：把缓存里的帧倒进成片 */
    "成片": "Video",
    /* 导出进度页的水位（标题区那颗小杯子的读屏文案） */
    "水位：已完成帧占总帧数的比例": "Water level: finished frames over total frames"
  });

  /* 带数字的整句只能走模式表（上面那条 DICT 只管逐字命中的固定文案）：
     「无脸 235 帧」是导出进度页旁路线上那句话，数目每次都不同。 */
  PATTERNS.push([/^无脸 (\d+) 帧$/, "No face · $1 frames"]);

  /* 补译（2026-12-27）：i18n 审计剩下的静态文案 + 动态模式 */
  Object.assign(DICT, {
    "发现新版本": "Update available",
    "以后再说": "Later",
    "源视频文件（图片目录请用「数据处理」）": "Source video file (use Processor for image folders)",
    "选择一个视频文件，或一个图片/项目目录": "Pick a video file, or an image/project folder",
    "对齐后的帧 / 人脸输出目录": "Aligned frames / faces output folder",
    "留空 = 视频同目录\\同名文件夹\\aligned（目录则用该目录\\aligned）": "Empty = <video folder>\\<same-name folder>\\aligned (for folders: <that folder>\\aligned)",
    "每 N 帧取一张（1~120）": "One frame every N (1–120)",
    "还没有预览图": "No preview yet",
    "实际使用的 ffmpeg（自动检测，不可编辑）。想换的话设环境变量 DFL_FFMPEG": "ffmpeg actually in use (auto-detected, read-only). Set DFL_FFMPEG to change it",
    "正在检测…": "Detecting…",
    "留空则与源文件同目录，加后缀 _sdr": "Empty = same folder as the source, with _sdr suffix",
    "视频切帧": "Video frames",
    "范围": "Range",
    "全帧导出：源视频每一帧都留一张，帧序与原片一致（不抽帧、不补帧）": "All frames: keep every frame of the source in its original order (no sampling, no interpolation)",
    "PNG 无损但占空间": "PNG is lossless but larger",
    "1 最好 · 31 最差（仅 JPG）": "1 best · 31 worst (JPG only)",
    "时间段": "Time range",
    "留空 = 全片；单位秒": "Empty = whole video; in seconds",
    "开始切帧": "Start cutting",
    "要切帧的视频文件": "Video file to cut",
    "选择一个视频文件": "Pick a video file",
    "帧输出目录": "Frame output folder",
    "留空 = 视频同目录的同名文件夹（视频.mp4 → 视频\\）": "Empty = a same-name folder next to the video (video.mp4 → video\\)",
    "起": "From",
    "止": "To",
    "正在切帧": "Cutting frames…",
    "已输出": "Written",
    "中断切帧": "Stop cutting",
    "开始计算角度": "Compute angles",
    "尚未加载数据 —— 点上面的「开始计算角度」": "No data yet — click “Compute angles” above",
    "俯仰 pitch": "Pitch",
    "返回模型选择": "Back to model list",
    "加载权重": "Load weights",
    "组装 DFM": "Assemble DFM",
    "写入文件": "Write file",
    "返回合成工作室": "Back to merge studio",
    "横幅调试": "Banner debug",
    "训练页常驻横幅（预训练提示那条）": "Persistent banner on the train page (the pre-training notice)",
    "正文": "Body",
    "配色": "Style",
    "蓝色 info": "Blue info",
    "黄色 warn": "Yellow warn",
    "红色 danger": "Red danger",
    "显示": "Show",
    "长正文": "Long body",
    "训练提示": "Training notice",
    "预训练结束：inter 已重置为随机初始化，原权重已备份（New416_SAEHD_inter.pth.pretrain-backup）": "Pre-training finished: inter was reset to random init, old weights backed up (New416_SAEHD_inter.pth.pretrain-backup)",
    "缓存": "Cache",
    "重新扫描": "Rescan",
    "清理": "Clean",
    "正在读取缓存清单…": "Reading cache manifest…",
    "字节码缓存必须清 —— 更新后如果不清，Python 可能继续跑旧 .pyc， 表现是「关于页显示新版本、行为却是旧的」。清完要重启一次才生效。": "Bytecode cache must be cleared — after an update Python may keep running old .pyc files: About shows the new version while the behaviour is old. Restart once after cleaning.",
    "设备自检": "Hardware self-test",
    "点一下量本机的真实卷积吞吐": "Click to measure real convolution throughput on this machine",
    "复制结果": "Copy result",
    "运行自检": "Run self-test",
    "快速导出 · 六段并行": "Fast export · six-stage parallel",
    "compose_frame_gpu（torch CUDA）：seamless 也走 GPU（Poisson/DST）；1080p 单脸下可能比 CPU 慢，起不来会自动回退并告警": "compose_frame_gpu (torch CUDA): seamless also runs on GPU (Poisson/DST); may be slower than CPU for a single 1080p face, falls back with a warning if it cannot start",
    "4.1-1123 定版：版本号改日期制（4.1-MMDD，同日多版 -b2），自动更新闭环（检查 → 下载 → 进度条 → 立刻重启）；提取器恢复目录输入并修掉带引号路径与 98% 假死；新增视频切帧；/api/state 2227 ms → 4 ms；里程碑按 git 历史逐模块核对": "4.1-1123 release: date-based versioning (4.1-MMDD, -b2 for multiple builds a day), end-to-end auto-update (check → download → progress → restart); extractor restores folder input, fixes quoted paths and the 98% hang; new video frame cutter; /api/state 2227 ms → 4 ms; milestones checked module-by-module against git history",
    "自动更新与轻量化：runtime 双环境合并（19.3 GB → 8.7 GB），关于页接 GitHub Release 只覆盖代码、不动 workspace 与 runtime；分辨率转换定稿 blend（lanczos + 伪逆），448 实测 PSNR 26.27 / SSIM 0.897": "Auto-update and slimming: runtime environments merged (19.3 GB → 8.7 GB); About page hooks GitHub Release and only replaces code, leaving workspace and runtime untouched; resolution conversion finalised as blend (lanczos + pseudo-inverse), 448 measured PSNR 26.27 / SSIM 0.897",
    "合成器多模型分趟导出打通：两个以上模型不再卡死，Pass 0 存 5 点、单模型趟按 chunk 产出原料，导出走分趟队列": "Merger multi-model multi-pass export fixed: two or more models no longer freeze; Pass 0 saves 5 points, per-model passes produce chunks, export uses a pass queue",
    "目录结构与依赖重整：后端按 backend_ 前缀拆模块、前端按 00~43 编号分片，合成改六阶段并行": "Layout and dependencies reorganised: backend split into backend_ modules, frontend into 00–43 numbered fragments, merger runs six stages in parallel",
    "遮罩与数据集链路成型：XSeg / SAM 遮罩、遮罩绘制工具、数据集处理（对齐 / 排序 / 打包）全部接入": "Mask and dataset pipeline complete: XSeg / SAM masks, mask editor, dataset processing (align / sort / pack) all wired in",
    "训练器与合成工作室成型：梯度累积、显存估算、真实视频播放器、多模型按脸换脸": "Trainer and merge studio complete: gradient accumulation, VRAM estimator, real video player, per-face multi-model swaps",
    "合成器与训练器接入网页 GUI，第一条从提取到导出的完整闭环打通": "Merger and trainer wired into the web GUI — the first complete extract-to-export loop works",
    "4.1 起步：Electron 桌面壳 + 网页 GUI 骨架、参数页四段式布局（标签 · 说明 · 控件）、吸顶搜索、下拉框主题化": "4.1 kickoff: Electron desktop shell + web GUI skeleton, four-part param rows (label · hint · control), sticky search, themed dropdowns"
  });
  PATTERNS.push(
    [/^GPU SM (\S+) · 引擎目录 (.+)$/, "GPU SM $1 · engine dir $2"],
    [/^已编译 · (INT8|BF16)$/, "Built · $1"],
    [/^这份引擎是 (INT8|BF16) 编译的$/, "This engine was built in $1"],
    [/^点击编译 (.+)（BF16）$/, "Click to build $1 (BF16)"],
    [/^点击编译 (.+)（INT8：会用 (.+) 的真实对齐脸校准 (\d+) 张，约 ([\d.]+) 分钟）$/, "Click to build $1 (INT8: calibrated on $3 real aligned faces from $2, ~$4 min)"],
    [/^引擎需更新，点击重新编译（BF16）$/, "Engine outdated — click to rebuild (BF16)"],
    [/^引擎需更新，点击重新编译（INT8：会用 (.+) 的真实对齐脸校准 (\d+) 张，约 ([\d.]+) 分钟）$/, "Engine outdated — click to rebuild (INT8: $2 faces from $1, ~$3 min)"],
    [/^构建日期 (\d+) 月 (\d+) 日$/, "Build date $1/$2"],
    [/^快速导出 ·\s*(.*)$/, "Fast export · $1"]
  );
  /* 训练预览网格（44-train-preview.js）与预览工具按钮 */
  Object.assign(DICT, {
    "src 原图": "src",
    "src 重建": "src-pred",
    "dst 原图": "dst",
    "dst 重建": "dst-pred",
    "换脸输出": "dst-src",
    "偏色原图": "color cast",
    "调色预览": "graded preview",
    "已排除": "Excluded",
    "打开文件夹并选中该文件": "Open folder and select the file",
    "排除此图": "Exclude this image",
    "从数据集中删除": "Remove from dataset",
    "恢复此图": "Restore this image",
    "放回数据集": "Put back in dataset",
    "复制图像": "Copy image",
    "复制文件名": "Copy file name",
    "关闭 (Esc)": "Close (Esc)",
    "窗口分辨率": "Window size",
    "复制当前预览大图": "Copy the full preview image",
    "刷新预览": "Refresh preview",
    "正在合成预览大图…": "Composing preview…",
    "已复制到剪贴板": "Copied to clipboard",
    "图像合成失败": "Failed to compose image",
    "预览合成失败": "Failed to compose preview",
    "预览图加载失败": "Failed to load preview",
    "剪贴板不可用，已下载图像": "Clipboard unavailable — image downloaded",
    "剪贴板不可用，已下载预览大图": "Clipboard unavailable — preview downloaded",
    "还没有预览图": "No preview yet"
  });
  PATTERNS.push(
    [/^已复制预览大图 · (\d+)×(\d+)$/, "Preview copied · $1×$2"],
    [/^已复制图像 · (\d+)×(\d+)$/, "Image copied · $1×$2"],
    [/^已复制文件名 · (.+)$/, "File name copied · $1"],
    [/^已排除 (src|dst) · (.+)$/, "Excluded $1 · $2"],
    [/^已恢复 (src|dst) · (.+)$/, "Restored $1 · $2"],
    [/^排除失败 · (.+)$/, "Exclude failed · $1"],
    [/^恢复失败 · (.+)$/, "Restore failed · $1"],
    [/^打开文件夹失败 · (.+)$/, "Could not open folder · $1"]
  );
  /* 动态标题 / 文本补译（预览页审计发现的 3 条） */
  Object.assign(DICT, {
    "还没有任何训练记录": "No training runs yet"
  });
  PATTERNS.push(
    [/^实际使用的 ffmpeg（来源：(.+)）。想换请设环境变量 DFL_FFMPEG$/, "ffmpeg actually in use (source: $1). Set DFL_FFMPEG to change it"],
    [/^compose_frame_gpu（torch CUDA）。seamless 也走 GPU（Poisson \/ DST）；1080p 单脸下可能比 CPU 慢，起不来会自动回退并告警$/, "compose_frame_gpu (torch CUDA). seamless also runs on GPU (Poisson / DST); for a single 1080p face it may be slower than CPU, falls back with a warning if it cannot start"]
  );
  Object.assign(DICT, {
    "compose_frame_gpu（torch CUDA）。seamless 也走 GPU（Poisson / DST）；实测 1080p 单脸下 detect 会被挤、整条线可能比 CPU 慢，起不来会自动回退并告警":
      "compose_frame_gpu (torch CUDA). seamless also runs on GPU (Poisson / DST); at 1080p single-face detect may get squeezed and the whole pipeline can be slower than CPU; falls back with a warning if it cannot start"
  });
  /* 预览查看器：-c 分支增强前后对比标签 */
  Object.assign(DICT, {
    "增强前": "Before",
    "增强后": "After"
  });
  /* 难样本重采样参数 + ae_dims 改名「隐空间大小」 */
  Object.assign(DICT, {
    "难样本重采样": "Hard-sample resampling",
    "0 = 关闭。每批最多用这个比例的位置重放 loss 偏高的样本（默认 0.25，上限 0.5）；loss 降回中位数附近就移出":
      "0 = off. Up to this fraction of each batch replays high-loss samples (default 0.25, max 0.5); samples drop out once their loss falls back near the median",
    "隐空间大小": "Latent size",
    "ae_dims：隐空间大小（瓶颈层），决定“能装下多少长相”":
      "ae_dims: latent (bottleneck) size — how much identity it can hold"
  });
  /* 预览查看器：差异面板标签与 Δ 均值 */
  PATTERNS.push(
    [/^差异 ×(\d+)$/, "Diff ×$1"],
    [/^Δ均值 R(\S+) G(\S+) B(\S+)$/, "mean Δ R$1 G$2 B$3"]
  );
  Object.assign(DICT, {
    "差异层": "Diff layer"
  });
  /* 只训练后处理(-c) 冻结选项 */
  Object.assign(DICT, {
    "只训练后处理(-c)": "Detail head only (-c)",
    "冻结 encoder / inter / decoder / skip，只训练 DetailHead 细节增强（仅 -c 分支有效，需重启生效）":
      "Freeze encoder / inter / decoder / skip and train only the DetailHead detail enhancement (-c branch only; restart to apply)"
  });
  window.I18N = {
    apply: apply,
    refresh: function () { apply(lang); },
    get: function () { return lang; },
    dict: DICT
  };

  function boot() {
    var saved = "zh";
    try { saved = window.localStorage.getItem("dfl-lang") || "zh"; } catch (e) {}
    apply(saved);
  }
  /* 脚本在 body 末尾，DOMContentLoaded 可能已经过去了，两种时机都要兜住 */
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
