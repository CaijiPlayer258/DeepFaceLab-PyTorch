# 显存回收审计 · 分片「进程隔离与孤儿占显存」（HEAD 10a6d61 / 4.1-1209-b0+2）

## 0. 三档结论速览

### ✅ 确认有问题（指到代码）
| # | 问题 | 位置 |
|---|---|---|
| P1 | \`_sweep_orphan_trainers\` 唯一判据是 cmdline 含 \`_dfl_train.py\`；导出/预览/遮罩/人脸身份/合成/TRT 六个显存占用者的 cmdline 全不含它 → 开服清扫对它们完全无效 | \`app/server/_common/runctl.py:42-43\` |
| P2 | 清扫只 \`p.kill()\` 顶层进程，**不做进程树**（与 \`_kill_train_tree\` 口径不一致）→ 引擎 spawn 出来的 prefetch 孙进程留下 | \`runctl.py:67\` vs \`runctl.py:845-872\` |
| P3 | serve.py 自身**没有任何 atexit / signal / console handler**；只有 3 个模块级 atexit（预览 / 遮罩 / 人脸身份）。导出子进程、\`_merge_runner.py\`、\`trt_build.py\`、\`convert_tf_to_torch.py\` 都没有登记 → 进程一死就成孤儿 | \`app/serve.py:47-116\`（全文无 atexit/signal） |
| P4 | \`_MAIN_LIFESPAN\` 是「**第一个 shutdown 赢**」的闸门，不是「主 lifespan 专用」：远端访问先关 → 杀掉正在跑的训练；主 lifespan 随后关 → 直接 return，训练成孤儿 | \`runctl.py:27, 138-142\`；远端 server \`app/server/app.py:391-399\`；serve 里 \`_remote_boot()\` 在 \`uvicorn.run\` **之前** \`serve.py:104-111\` |
| P5 | DFM 导出进程句柄是 \`_export_worker\` 的**局部变量**，没有全局登记、没有取消接口、没有收尾 kill；父进程死掉时 \`_restore_dats\` 永不执行 → \`_data.dat\` 被孤儿改写后不回滚 | \`runctl.py:215-299\`（proc 在 228，还原在 259，还原函数 199-212） |
| P6 | 导出**不做显存闸门**：\`/api/models/{name}/export\` 只查 \`_export_job["running"]\`，不查训练是否在跑、也不释放合成/预览会话；而训练启动那一路是释放的（对比见「已正确」C2） | \`backend_models/routes.py:291-298\` vs \`backend_train/routes.py:127-133\` |
| P7 | \`_PreviewWorkerPool\`（N 进程池）**是死代码**：只在两处 import，从未实例化 → 「导出 worker 进程池」这一路根本不存在，项目导出实际是 serve.py 本进程一份会话；预算里的 procs/worker 只是账 | \`backend_merge/preview.py:706-809\`；import 在 \`routes_merge.py:180\`、\`pipeline_project.py:1569\`；承认在 \`pipeline_project.py:431-439\` |

### ⚠️ 可疑、需要实测
| # | 疑点 | 位置 |
|---|---|---|
| S1 | \`export_dfm.py\` 到底吃多少显存？（注释里把它当「占显卡的程序」之一：\`runctl.py:622\`）——需实测孤儿导出进程的 \`nvidia-smi\` 占用 | \`app/tools/migrate/export_dfm.py\` |
| S2 | \`_merge_runner.py\` 父进程死后是否自尽：进度输出 \`_prog_raw\` **没有 try**（\`merge_runner.py:152-153\`），而它多半在 worker 线程里被调 → 断管只死线程、进程继续跑（继续占显存 + 写帧） | \`merge_runner.py:152-153, 180-197\` |
| S3 | WebUI 模式关终端 → CTRL_CLOSE_EVENT 是否绕过 atexit（理论上是；见第 3 节验证命令） | \`serve.py:111\` |
| S4 | psutil 父 PID 复用：父进程死后 PID 被无关进程占用 → 永远判「有人管」→ 孤儿永不清扫 | \`runctl.py:56-66\` |
| S5 | 项目导出走本进程一份会话（\`pipeline_project.py:397-410\`），所以「导出后不释放」是 ORT arena 在 serve.py 里，不是孤儿；是否回收到位要看 \`_vram_release_inproc\` 的调用点是否覆盖取消/异常路径 | \`vram.py:638-690\` |

### ✔️ 已经正确
| # | 事实 | 位置 |
|---|---|---|
| C1 | 训练退出走「先 /request-quit 软退、30s 超时再 \`_kill_train_tree\`」，杀之前先置 stopping/ok 避免假「退出码 15」；树杀含 recursive children | \`runctl.py:129-160, 845-872\`；\`backend_train/routes.py:213-278\` |
| C2 | 训练启动前主动放掉本进程合成会话 + 预览 worker 会话 | \`backend_train/routes.py:125-133\` |
| C3 | 预览 worker 卸模型后若空闲没涨（WDDM 释放≠归还）→ 连**进程**一起回收 | \`backend_merge/vram.py:484-511\` |
| C4 | 预览 worker 在父进程死后**自尽**：主循环 \`for line in _IN\` 读 stdin，EOF 即退出；写管道异常被 \`_say\` 吞掉不会卡住；父侧另有 10 分钟空闲 self-close | \`preview_worker.py:641-687, 30-39\`；\`preview.py:303-321\` |
| C5 | 遮罩 AI worker 同样读 stdin，EOF 打印「stdin 关了，退出」并结束；另有 \`--idle 600\` 兜底 + atexit stop | \`backend_mask/painter.py:1189-1207, 595, 1099-1102, 1396\` |
| C6 | 人脸身份常驻进程 \`for line in sys.stdin\`，EOF 退出 + atexit reset | \`backend_faces/faceid.py:905-919\`；\`backend_oneshot/routes.py:452\` |
| C7 | \`_merge_runner.py\` 是唯一用了 Job Object（KILL_ON_JOB_CLOSE）的地方，取消/被杀时它自己的 ffmpeg + mp worker 被内核一起收 | \`merge_runner.py:278-340, 1480\` |
| C8 | 桌面壳 \`killBackend\` 已改 taskkill /T，且挂在 window-all-closed / before-quit / will-quit / 更新重启 | \`desktop/main.js:194-218, 220-225, 122-127\` |
| C9 | 单实例锁，避免第二个 serve 开服清扫把第一个的训练杀掉 | \`desktop/main.js:148-160\`；清扫的「父活着绝不动手」规则 \`runctl.py:56-66\` |
| C10 | 子进程统一 CREATE_NO_WINDOW，且补到 \`_winapi.CreateProcess\` 层（multiprocessing spawn 的孙进程也带） | \`_common/bootstrap.py:15,36-42\`；\`_common/nowin.py:25-50\` |

## 1. (a) 三条链路怎么起的

**全部是 \`subprocess.Popen\` 起新解释器，不是 multiprocessing**（multiprocessing 只出现在 4.0 引擎内部，且 \`engine/main.py:2-4\` 强制 spawn）。

| 占用者 | 启动点 | 真实命令行（判据就靠这个） |
|---|---|---|
| 训练 | \`runctl.py:463-474\` → Popen \`runctl.py:655-658\`（\`stdin=DEVNULL\`, \`_NO_WINDOW\`），由 daemon 线程起：\`backend_train/routes.py:135\`；句柄进模块全局 \`_train_proc\`（\`runctl.py:659\`, 定义 316） | \`python <root>\\app\\server\\_dfl_train.py train --training-data-src-dir … --webui-port 6790 …\` |
| DFM 导出 | \`runctl.py:215\` → Popen **228-230**（无 stdin 重定向、无环境隔离），daemon 线程起：\`backend_models/routes.py:298\`；句柄**不落地** | \`python <root>\\app\\tools\\migrate\\export_dfm.py --model SAEHD --model-dir … --force-name X\` |
| 预览 worker | \`preview.py:193\` → Popen **217-221** \`[py, script, root]\`；脚本由源码 sha1 名落盘：\`preview.py:181-191\`；单例 \`_WORKER\`（\`preview.py:533\`） | \`python %TEMP%\\dfl41_merge_preview\\preview_worker_<sha1:10>.py <engine_root>\` |
| 遮罩 AI worker | \`painter.py:1265\` → Popen **1289-1291** | \`python %TEMP%\\dfl_mask_worker\\mask_worker_<sha1:10>.py --engine … --device auto --idle 600\` |
| 人脸身份常驻 | \`backend_oneshot/routes.py:300\` → Popen **314-318** | \`python -m server._faceid_cli --serve\` |
| 合成 / 快速导出 runner | \`merge_run.py:442-444\` → Popen **462-465**，句柄 \`_merge_proc\` | \`python <root>\\app\\server\\_merge_runner.py --frames … --aligned …\` |
| TensorRT 编译 | \`backend_engines/routes.py:112-139\` | \`python <root>\\app\\server\\backend_models\\trt_build.py --onnx … --bf16\` |
| 项目/视频导出换脸 | **不是进程**：serve.py 本进程 \`ThreadPoolExecutor\` + 一份 dfm/XSeg 会话（\`pipeline_project.py:397-410, 344\`），只有 ffmpeg 是子进程 | — |
| 训练内部 prefetch | 引擎 \`multiprocessing.Process(..., daemon=True)\`：\`SampleLoaderV4.py:591\` | \`python -c "from multiprocessing.spawn import spawn_main…"\` |

**父崩溃 / 被 kill 时子进程会不会活下来**: 
- 没有任何 Job Object / kill-on-close 绑定 serve.py（全仓库只有 \`merge_runner.py:278-340\` 用了 Job，且是绑它自己）；\`daemon=True\` 只对 multiprocessing 生效（且只在**正常退出**时由 atexit 收，TerminateProcess 时同样漏）。
- 因此 **serve.py 一死，训练/导出/runner/TRT 全部存活**；预览/遮罩/人脸身份靠 stdin EOF 自尽。
- 更糟的是 \`bootstrap.py:36-42\` + \`nowin.py:37-46\` 给**每个**子进程加了 CREATE_NO_WINDOW → 子进程各自有（隐藏）控制台，不在父控制台的控制组里 → 关终端时的 CTRL_CLOSE_EVENT 打不到它们。

**terminate/kill 清单**：\`proc.py:14-53\` \`_kill_proc_tree\`（terminate 子→父）；\`runctl.py:845-872\` \`_kill_train_tree\`（psutil children.kill + 父 kill + wait 10）；\`runctl.py:67\` 单个 \`p.kill()\`；\`preview.py:323-360\` 软退→树杀；\`painter.py:1327-1340\`；\`routes.py:290-297\`（faceid）；\`merge_runner.py:239-275\`（taskkill /F /T）。

## 2. (b) \`_sweep_orphan_trainers\` 只覆盖了训练，漏掉 6 类

判据只有一行：\`runctl.py:42-43\` \`if "_dfl_train.py" not in cmd or p.pid == mine: continue\`。它是**字符串**匹配，而上面表里另外 6 个显存占用者的命令行里一个都**没有** \`_dfl_train.py\`：

1. \`export_dfm.py\`（DFM 导出）—— 漏
2. \`preview_worker_<sha>.py\`（合成器预览，最多 3 份 DFM + XSeg 常驻）—— 漏
3. \`mask_worker_<sha>.py\`（遮罩 AI，torch CUDA）—— 漏
4. \`server._faceid_cli --serve\`（ArcFace 常驻）—— 漏
5. \`_merge_runner.py\` + 它 spawn 的 multiprocessing 子进程 —— 漏
6. \`trt_build.py\`（编译期占显存）—— 漏

另外两点：
- 清扫时机只有两处：\`_startup_sweep\`（\`runctl.py:115\`，开服）和 \`/api/train/stop\` 发现没在训练时（\`backend_train/routes.py:221\`）。**没有周期性清扫**，所以本次进程内产生的孤儿永远不会被自己扫。
- \`p.kill()\`（67）不是树杀 → 命中的训练进程被清扫时，它的 spawn prefetch 孙进程（\`SampleLoaderV4.py:591\`）各自变孤儿；\`_dfl_train.py\` 本体是单进程（\`_dfl_train.py:38-53\` 是原地 main()，不是 exec 转发），所以顶层能靠 cmdline 认出来，只有孙进程认不出。

## 3. (c) serve.py 自己退出时清了什么

**serve.py 全文无 atexit / 无 signal / 无 SetConsoleCtrlHandler**（\`app/serve.py:47-116\`，唯一退出口是 \`uvicorn.run(...)\` 第 111 行）。

优雅退出（Ctrl+C / SIGINT，uvicorn 自己装了处理器）→ 会跑：
1. FastAPI lifespan shutdown → \`runctl._shutdown_cleanup\`（\`app.py:182\` → \`runctl.py:875-882\` → \`129-160\`）：只收**训练**，而且先被 \`_MAIN_LIFESPAN\` 闸门拦一次（见 P4）。
2. 解释器 atexit（**只有 3 个**）：预览 worker \`preview.py:818\`、遮罩 worker \`painter.py:1396\`、人脸身份 \`backend_oneshot/routes.py:452\`。
3. 未登记、因此不会被收：\`export_dfm.py\`（P5）、\`_merge_runner.py\`、\`trt_build.py\`、\`convert_tf_to_torch.py\`、所有 ffmpeg。

非优雅退出（WebUI 关终端 / 任务管理器结束 / 被 taskkill 掉 electron 后 serve 自己崩）→ lifespan shutdown 与 atexit **都不跑** → 训练（\`runctl.py:845\` 的树杀不会有人调）+ 上面第 3 条全部留下。

P4 的两个方向（都能复现）：
- 远端访问开着 → 用户在设置里关掉远端：\`app.py:391-399\` 的 \`uvicorn.Server.run()\` 走 lifespan shutdown → 此时 \`_MAIN_LIFESPAN\` 还是 False → **真的去杀训练**（\`runctl.py:143-160\`）。
- 于是主 lifespan 退出时 \`_MAIN_LIFESPAN\` 已是 True → \`runctl.py:139-141\` 打印「次级 lifespan…跳过清理」→ **训练成孤儿**，显存不还。

验证命令（PowerShell）：
\`\`\`powershell
# 1) 谁在占显存
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
# 2) 按命令行认孤儿（这里列的是 sweep 认不出的那些）
Get-CimInstance Win32_Process |
  ? { $_.CommandLine -match 'preview_worker|mask_worker|export_dfm|_merge_runner|_faceid_cli|trt_build|_dfl_train' } |
  select ProcessId,ParentProcessId,Name,CommandLine | ft -wrap
# 3) 关终端后复查：ParentProcessId 指向的 PID 是否已不存在（= 孤儿）
\`\`\`

## 4. (d) 会留下占显存孤儿的完整清单

| 场景 | 留下谁 | 会自己死吗 |
|---|---|---|
| GUI 正常关窗 | 无（taskkill /T 一次收完） | — |
| GUI 里 electron.exe 被强杀 / 崩溃 / 更新中途断电 | serve + 全部子进程 | 预览/遮罩/人脸身份：stdin EOF 自尽；**训练：永久挂着**（引擎 trainer 线程死在断管上、主线程继续等）；导出/runner/TRT：不确定（S1/S2） |
| WebUI 模式关终端窗口 | 同上（无信号、无 atexit） | 同上 |
| 任务管理器结束 python.exe | 同上 | 同上 |
| 关远端访问（P4） | 训练被误杀；随后主 lifespan 关时**跳过**清理 → 下次开服留孤儿 | 开服 sweep 只清训练 |
| 导出进行中进程被杀（P5） | \`export_dfm.py\` + 被改写的 \`_data.dat\` | 断管后某次 flush 才死；\`_restore_dats\` 永不执行 |
| 合成/快速导出中进程被杀 | \`_merge_runner.py\`（+ Job 内的 ffmpeg 若它自己死则一起死；它是孤儿就不死） | 取决于断管打在主线程还是 worker 线程（S2） |
| TRT 编译中进程被杀 | \`trt_build.py\` | 会跑完才退（几分钟） |
| 训练中进程被杀（非正常） | \`_dfl_train.py\` + spawn prefetch 孙进程 | 否；下次开服 sweep 只清顶层（P2），孙进程漏 |
| 两个 4.1 实例共用 workspace | 后被单实例锁堵住（已修） | — |

## 5. 建议（按性价比）
1. 把 sweep 判据从「一个文件名」换成「占用者白名单 + 父进程判死」：\`export_dfm.py | preview_worker_ | mask_worker_ | _faceid_cli | _merge_runner.py | trt_build.py | _dfl_train.py\`，命中且父死 → **树杀**（复用 \`proc._kill_proc_tree\`），并把 \`_startup_sweep\` 同时挂到远端 lifespan 的 startup 上。
2. serve.py 里给 serve 自己装 \`KILL_ON_JOB_CLOSE\` 的 Job Object（照抄 \`merge_runner.py:278-340\`），把所有子进程 \`AssignProcessToJobObject\` —— 一条就把 GUI/WebUI/任务管理器三条路的孤儿全堵死。
3. \`_export_worker\` 的 proc 提到模块级（\`_export_proc\` + 取消接口），并在 finally 里 \`_kill_proc_tree\`；导出前套 \`_vram_reclaim_once\` 与「训练在跑就 409」。
4. \`_MAIN_LIFESPAN\` 换成「主 lifespan 身份」判定（例如只认 \`sys.argv\` 主 serve 的那一个，或在 \`_remote_start\` 时给它一个独立 app 副本 \`copy.copy(app)\` 或独立路由），而不是「第一个 shutdown 赢」。
5. 训练 shim 里给引擎 stdout 加个 watchdog（父 stdin 关 / 管道 EPIPE → \`os._exit\`），让孤儿训练能自杀 —— 比事后清扫更省事。
