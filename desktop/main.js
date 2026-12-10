/* DeepFaceLab 4.1 — Electron 外壳。
 *
 * 它只做三件事：拉起 Python 后端、等端口、开一个窗口指向它。
 * 界面全部在 app/web，换壳（Tauri / 浏览器直开）都不用动界面代码。
 */
const { app, BrowserWindow, ipcMain, shell, dialog } = require("electron");
const { spawn } = require("child_process");
const path = require("path");
const fs = require("fs");

// ★ 关掉 Chromium 的硬件加速。
//
// 训练时 Chromium 的 GPU 进程会和 PyTorch 抢同一张显卡 —— 窗口里那些
// 折线图、渐变、合成层全是在 GPU 上画的。实测（416 / bs2 / GAN 关）：
//
//     训练页停在前面        步时 ~320 ms
//     切到终端 / 窗口最小化  步时 ~267 ms
//
// 20% 的差距，而这个界面只是表格 + 一条折线图，软件渲染完全够用。
// 另外实测过：后端每 2 秒轮询 /api/train/status + /api/models/*/stats
// 对步时没有任何影响（中位差 +1ms），所以瓶颈确实在渲染这一侧。
//
// 想恢复硬件加速：设环境变量 DFL_GPU_RENDER=1
if (String(process.env.DFL_GPU_RENDER || "") !== "1") {
  app.disableHardwareAcceleration();
}

const ROOT = path.resolve(__dirname, "..");
const PY_CANDIDATES = [
  // 合并后的单环境优先（venv 的 python.exe 在根上，不在 Scripts 里）
  path.join(ROOT, "runtime", "unified", "pythonw.exe"),
  path.join(ROOT, "runtime", "unified", "python.exe"),
  // 旧的双环境布局
  path.join(ROOT, "runtime", "server", "Scripts", "pythonw.exe"),
  path.join(ROOT, "runtime", "server", "Scripts", "python.exe")
];
const PY = PY_CANDIDATES.find((p) => fs.existsSync(p)) || PY_CANDIDATES[1];
const SERVE = path.join(ROOT, "app", "serve.py");

let win = null;
let pyProc = null;

function startBackend() {
  return new Promise((resolve, reject) => {
    const logFile = path.join(ROOT, "_electron_backend.log");
    const out = fs.openSync(logFile, "w");
    pyProc = spawn(PY, [SERVE], {
      cwd: path.join(ROOT, "app"),
      env: { ...process.env, PYTHONUNBUFFERED: "1", PYTHONIOENCODING: "utf-8", DFL_LAUNCH_MODE: "gui" },
      stdio: ["ignore", out, out],
      windowsHide: true
    });

    let buf = "";
    const timer = setTimeout(() => reject(new Error("backend timeout")), 25000);

    const tail = () => {
      try {
        return fs.readFileSync(logFile, "utf8");
      } catch (e) {
        return "";
      }
    };

    pyProc.on("exit", (code) => {
      clearTimeout(timer);
      if (code !== 0) reject(new Error("backend exited " + code + "\n" + tail()));
    });

    const poll = setInterval(() => {
      const text = tail();
      const m = text.match(/PORT=(\d+)/);
      if (m) {
        clearInterval(poll);
        clearTimeout(timer);
        resolve(Number(m[1]));
      } else if (text.includes("Traceback")) {
        clearInterval(poll);
        clearTimeout(timer);
        reject(new Error(text));
      }
    }, 200);
  });
}

async function createWindow(port) {
  win = new BrowserWindow({
    width: 1180,
    height: 760,
    minWidth: 1040,
    minHeight: 680,
    frame: false,
    icon: path.join(__dirname, "app.ico"),
    backgroundColor: "#ffffff",
    show: false,
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      contextIsolation: true,
      nodeIntegration: false
    }
  });

  /* ready-to-show 在渲染进程首次绘制后才会触发；页面若卡住窗口就永远不显示。
     用「加载完成」和「兜底 3 秒」双保险。 */
  let shown = false;
  const showOnce = () => {
    if (shown) return;
    shown = true;
    try { win.show(); } catch (e) {}
  };
  win.once("ready-to-show", showOnce);
  win.webContents.once("did-finish-load", showOnce);
  setTimeout(showOnce, 3000);
  win.webContents.setWindowOpenHandler(({ url }) => {
    shell.openExternal(url);
    return { action: "deny" };
  });
  await win.loadURL("http://127.0.0.1:" + port + "/");
}

const THEME_BG = { dark: "#12121b", light: "#ffffff" };
ipcMain.on("win:theme", (_e, t) => {
  try { if (win) win.setBackgroundColor(THEME_BG[t] || "#ffffff"); } catch (err) {}
});

/* 主题切换用的真·位图快照：capturePage 出来的 PNG 喂给 mask-image 绝对可靠，
   不会有任何图层逃出裁剪（DOM 克隆那套在 Chromium 上做不到这件事）*/
ipcMain.handle("win:shot", async () => {
  if (!win) return "";
  try {
    const img = await win.webContents.capturePage();
    return img.toDataURL();
  } catch (e) {
    return "";
  }
});

/* 更新安装完成后重启：先杀掉后端，再 relaunch 自己 */
ipcMain.handle("app:restart", async () => {
  try { killBackend(); } catch (e) {}
  try { app.relaunch(); } catch (e) {}
  setTimeout(() => { try { app.exit(0); } catch (e) {} }, 300);
  return true;
});

ipcMain.handle("win:open", (_e, url) => {
  try {
    if (typeof url === "string" && /^https?:\/\//i.test(url)) shell.openExternal(url);
  } catch (err) {}
});

ipcMain.handle("win:minimize", () => win && win.minimize());
ipcMain.handle("win:maximize", () => {
  if (!win) return;
  win.isMaximized() ? win.unmaximize() : win.maximize();
});
ipcMain.handle("win:close", () => win && win.close());

app.setAppUserModelId("com.caijiplayer.deepfacelab");

/* 单实例锁：两个 4.1 同时开着 = 两个 serve.py 共用同一个 workspace/model，
   后启动的那个在 _startup_sweep 里会把前一个**正在跑**的训练当孤儿 psutil.kill()，
   退出码正好是 15，而且不置 stopping —— 界面上就是红色「训练失败 · 训练进程退出码 15」，
   用户完全没点过停止。这是能拼出该现象的唯一路径，所以从这里堵。 */
const __gotLock = app.requestSingleInstanceLock();
if (!__gotLock) {
  app.quit();
} else {
  app.on("second-instance", () => {
    try {
      if (!win) return;
      if (win.isMinimized()) win.restore();
      win.show();
      win.focus();
    } catch (e) {}
  });
}

ipcMain.handle("dialog:file", async (e, title, filters) => {
  const r = await dialog.showOpenDialog(win, {
    title: title || "选择文件",
    properties: ["openFile"],
    filters: filters || [
      { name: "视频", extensions: ["mp4", "mov", "mkv", "avi", "webm", "m4v", "flv", "wmv"] },
      { name: "全部", extensions: ["*"] },
    ],
  });
  return r.canceled ? "" : (r.filePaths[0] || "");
});

ipcMain.handle("dialog:dir", async (e, title) => {
  const win = BrowserWindow.fromWebContents(e.sender);
  const r = await dialog.showOpenDialog(win, {
    title: title || "选择目录",
    properties: ["openDirectory", "createDirectory"]
  });
  return r.canceled ? "" : (r.filePaths[0] || "");
});

app.whenReady().then(async () => {
  try {
    const port = await startBackend();
    await createWindow(port);
  } catch (e) {
    const { dialog } = require("electron");
    dialog.showErrorBox("DeepFaceLab 启动失败", String(e.message || e));
    app.quit();
  }
});

function killBackend() {
  if (!pyProc || pyProc.killed) { pyProc = null; return; }
  const pid = pyProc.pid;
  /* ★ 必须杀**整棵树**，不能只 kill 直接子进程。
   *
   * serve.py 会再拉起训练进程（引擎 main.py），训练又拉起 SampleLoaderV4 的
   * prefetch worker。Windows 上父进程退出**不会**带走子进程，所以以前关掉 GUI
   * 之后：训练进程带着它的 worker 变成孤儿，一直占着 7 GB 显存不放。
   * 用户再开 GUI 点「开始训练」→ 新进程分配不到显存 → 起不来。
   * 现场见过三次（训练进程 PID 53560 的父 20924 已退出、worker 45800/50588
   * 的父 53560 又退出，全都只能手动 taskkill）。
   *
   * taskkill /T 是 Windows 上杀进程树的可靠办法（`/T` = 连同子进程）。
   */
  try {
    if (process.platform === "win32") {
      spawn("taskkill", ["/T", "/F", "/PID", String(pid)], { windowsHide: true });
    } else {
      pyProc.kill("SIGTERM");
    }
  } catch (e) {
    try { pyProc.kill(); } catch (e2) {}
  }
  pyProc = null;
}

app.on("window-all-closed", () => {
  killBackend();
  app.quit();
});
app.on("before-quit", killBackend);
app.on("will-quit", killBackend);
