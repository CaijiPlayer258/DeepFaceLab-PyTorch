# 55 · 两种启动模式：WebGUI 与 WebUI

> 这两个名字容易混。**WebGUI = 打开一个窗口的应用；WebUI = 在终端里跑一个服务。**
> 它们对「后端什么时候该退出」的要求正好相反，所以必须分开，不能只留一个入口。

---

## 一览

| | **WebGUI** | **WebUI** |
|---|---|---|
| 入口 | `RunGUI.bat` | `RunWebUI.bat` |
| 形态 | 打开一个窗口（Electron 外壳） | 只在终端跑服务，自动打印地址 |
| 交互 | 窗口里点 | 浏览器打开那个地址 |
| **后端生命周期** | **关窗口 = 后端（含训练）跟着退出** | **关终端 = 服务停止** |
| 适合 | 自己这台机器上干活 | 远程访问 / 挂后台 / 给别人用 |

---

## WebGUI（`RunGUI.bat`）

```
RunGUI.bat
  → desktop\node_modules\electron\dist\electron.exe .
      → desktop/main.js: startBackend()
          → spawn(pythonw, app\serve.py, env={DFL_LAUNCH_MODE: "gui"})
              → 读 stdout 里的 PORT=xxxx
          → createWindow(port) 打开窗口指向 http://127.0.0.1:<port>/
```

### 关窗口时发生什么

```javascript
app.on("window-all-closed", () => { killBackend(); app.quit(); });
app.on("before-quit", killBackend);
app.on("will-quit", killBackend);
```

`killBackend()` 用 **`taskkill /T /F /PID`**（`/T` = 连同子进程）。

**这里曾经只用 `pyProc.kill()`，只杀直接子进程。** 但进程树是这样的：

```
serve.py
  └─ 训练进程（引擎 main.py）
       └─ SampleLoaderV4 prefetch worker × N
```

Windows 上父进程退出**不带走子进程**。于是关掉 GUI 之后训练进程和它的 worker
全变成孤儿，一直占着 7 GB 显存。用户再开 GUI 点「开始训练」→ 分配不到显存
→ **起不来**。现场见过三轮，全都只能手动 `taskkill`。

---

## WebUI（`RunWebUI.bat`）

```
RunWebUI.bat
  → python app\serve.py --webui --open --port 8760
      → 打印 [webui] 服务已启动，用浏览器打开：http://127.0.0.1:8760/
      → 1.5 秒后 webbrowser.open(...)
      → 前台阻塞在 uvicorn.run(...)
```

**没有 Electron，没有窗口。** 终端窗口就是服务的生命线 —— 关掉它进程就结束。

### `serve.py` 的开关

```
--webui   标记 WebUI 模式：打印使用提示，明确「关窗口就停」
--open    启动完自己开浏览器（WebGUI 模式不开，窗口已经够了）
--port N  固定端口（被占自动退回自动选）
```

`desktop/main.js` 会给后端注入 `DFL_LAUNCH_MODE=gui`，serve.py 据此不重复开浏览器。

---

## ⚠️ 两种模式不能同时开

`serve.py` 启动时会跑 `_startup_sweep()` → `_sweep_orphan_trainers()`，把
**父进程已退出**的训练进程清掉（判据在 `runctl.py:56-67`，注释写着「宁可留一个孤儿
占显存，也不能杀掉别人正在用的训练」）。

所以：**GUI 正在训练时再开一个 WebUI 窗口，两个 serve 抢同一个 workspace，
后启动的那个会把前一个的训练当孤儿清掉。** `main.js` 的单实例锁防的也是同一类冲突。

要并存请先停掉一边的训练。

---

## 训练启动前的显存护栏

开 GAN 会让显存需求从 ~6933 涨到 **~7535 MB**（判别器的权重 70 + 优化器 140
+ 梯度 70 + 激活 ~330）。8 GB 卡扣掉系统占用只剩 ~7400，**差 400 多 MB**。

这时 PyTorch 不会报错退出，而是把分配回退到 host 内存 —— 进程私有内存涨到
11 GB、系统内存见底、每步都在 pagefile 上换进换出，表现是「点了开始训练，日志
停在 `SampleLoaderV4` 之后再也不出迭代」。

`runctl.py` 在 `Popen` 之前会查一次 `torch.cuda.mem_get_info()`，空闲 < 6800 MB
就打印具体建议（关占用程序 / batch 2→1 / 开 gradient_checkpointing）。
**只提示，不自动改配置** —— 自动改 batch_size 会悄悄改变训练行为，事后很难发现。


### 实测账（DF-UDT416 / batch=2 / 开 GAN）

```
权重 769 + 优化器 1538 + 梯度 769 + 输入 8 + 激活 3552 + 系统 900 = 7536 MB
8 GB 卡扣掉系统占用约 7400 MB  →  差 136 MB

打开 opt_m_bf16：优化器 1538 → 1154 MB（省 384 MB）
总需求 7536 - 384 = 7152 MB  →  够跑

对照：batch_size 2 → 1，激活 3552 → 1776，总需求 5760 MB（余量 1640 MB）
```

**所以只需要开 `opt_m_bf16`，不用降 batch。** 开关在参数页「优化器一阶矩 BF16」，
默认关。它只改优化器状态 m 的存储精度，速度无变化（`docs/47` 实测 -0.76 GB）。
