"""只跑后端，不建窗口。给 Electron / 浏览器调试用。

启动后会往 stdout 打一行 PORT=xxxx，外壳读它拿端口。
"""
from __future__ import annotations

import os
import socket
import sys
from pathlib import Path

# ── 显存分配器配置：这里**故意不设** PYTORCH_CUDA_ALLOC_CONF ──
#
# 试过 `expandable_segments:True` —— PyTorch 在 Windows 上直接告警
#   UserWarning: expandable_segments not supported on this platform
# 设了等于没设。
#
# `garbage_collection_threshold` / `max_split_size_mb` 在本机实测（8 轮不同尺寸
# 反复分配 + empty_cache）与不设完全一致：碎片 0 MB、空闲 6999 MB、峰值 1736 MB、0 次 OOM。
# 也就是说当前负载下没有可观测收益，加了只是多一层没人验证的开关，所以不加。
#
# 真正该做的不是调分配器参数，而是**确保该调 empty_cache 的地方真的调了、且进程真的退出**。
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# 4.0 引擎代码收在 app/engine/：server 里那些 "from core… / from DFLIMG…"
# 是惰性 import，不在这里加路径会在第一次调用时炸。
ENGINE = ROOT / "engine"
if ENGINE.is_dir() and str(ENGINE) not in sys.path:
    sys.path.append(str(ENGINE))


def _free_port(start: int = 8760) -> int:
    for p in range(start, start + 60):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", p)) != 0:
                return p
    raise RuntimeError("no free port")


def _apply_flags(argv) -> None:
    """命令行开关。目前只有 --mock：把 B 站相关路由切到占位数据。

    占位数据以前是默认行为（前端 biliMockFetch 直接随机生成），现在反过来：
    默认全真，只有显式 --mock（或等价的环境变量 DFL_BILI_MOCK=1）才给占位。
    """
    # --open：启动完自己开浏览器（WebUI 模式用；GUI 模式由 Electron 开窗口，不重复开）
    if "--open" in argv or os.environ.get("DFL_OPEN_BROWSER") == "1":
        os.environ["DFL_OPEN_BROWSER"] = "1"
    if "--webui" in argv or os.environ.get("DFL_LAUNCH_MODE") == "webui":
        os.environ["DFL_LAUNCH_MODE"] = "webui"
    if "--mock" in argv:
        os.environ["DFL_BILI_MOCK"] = "1"
        print("[mock] DFL_BILI_MOCK=1：B 站列表/下载将返回占位数据", flush=True)


def main() -> int:
    # 先把 stdout/stderr 接上 tee，后面所有输出（含 uvicorn、训练、提取、合成）
    # 都会进内存环形缓冲 + _server_output.log，界面的「输出」页读的就是它。
    # 必须在 import uvicorn 之前装，否则 import 期的告警会漏掉。
    try:
        from server._common import output_log
        output_log.install()
    except Exception as _e:
        print('[output] tee 安装失败（不影响使用）：%s' % _e, flush=True)

    # ★ 让 requests 能验证系统证书链。
    #
    # 背景：certifi 自带的 cacert.pem 在装了中间人代理（企业代理 / 杀软 HTTPS 扫描）
    # 的机器上验证不了部分站点。实测 download.pytorch.org（VGG16 权重的下载源）报
    #   SSLError: CERTIFICATE_VERIFY_FAILED: unable to get local issuer certificate
    # 而 PowerShell 能拿到 200 —— 因为它用 Windows 证书存储，那里有代理的私有根证书。
    # 结果就是界面上点「下载权重」永远 0 MB / 0 MB。
    #
    # 这里在启动时把系统证书导成 PEM 并设 REQUESTS_CA_BUNDLE，
    # 影响本进程内所有 requests 调用（VGG 权重下载就是其中之一）。
    try:
        import ssl as _ssl
        import base64 as _b64
        from pathlib import Path as _Path
        _ca = _Path(__file__).resolve().parent.parent / "runtime" / "ca-bundle-system.pem"
        if not _ca.is_file():
            _ctx = _ssl.create_default_context()
            _ctx.load_default_certs()
            _ders = _ctx.get_ca_certs(binary_form=True)
            if _ders:
                _parts = []
                for _d in _ders:
                    _b = _b64.encodebytes(_d).decode().replace("\n", "")
                    _parts.append("-----BEGIN CERTIFICATE-----\n%s\n-----END CERTIFICATE-----\n" % _b)
                _ca.parent.mkdir(parents=True, exist_ok=True)
                _ca.write_text("".join(_parts), encoding="ascii")
        if _ca.is_file():
            os.environ.setdefault("REQUESTS_CA_BUNDLE", str(_ca))
            os.environ.setdefault("SSL_CERT_FILE", str(_ca))
            print("[tls] 使用系统证书链（%d KB）：%s" % (_ca.stat().st_size // 1024, _ca.name), flush=True)
    except Exception as _e:
        print("[tls] 系统证书链准备失败（不影响其它功能）：%s" % _e, flush=True)
    # ★ 把本进程绑进 KILL_ON_JOB_CLOSE 的 Job Object（仅 Windows）。
    #
    # 这一条堵死「serve 一死，子进程全变孤儿继续占显存」的三条路：
    #   · GUI 里 Electron 被强杀 / 崩溃 / 更新中途断电
    #   · WebUI 模式直接关终端窗口
    #   · 任务管理器结束 python.exe
    # 这三种都是 TerminateProcess，**不给进程任何执行机会** —— 所以 lifespan
    # shutdown 和 atexit 都不会跑，只有内核级的 Job 才收得住。
    #
    # 而这些子进程（训练 / 导出 / 预览 / 遮罩 / 合成 / TRT）各自占几百 MB 到几 GB
    # 显存，一直挂着直到手动 taskkill，下次开训就分配不到显存。
    #
    # 失败（非 Windows / 嵌套 Job 不被允许）就静默退回原有路径，不会更糟。
    try:
        from server._common import jobobj as _jobobj
        if _jobobj.install():
            print("[job] 已绑定 Job Object（KILL_ON_JOB_CLOSE）：本进程退出时子进程树一并结束", flush=True)
    except Exception as _e:
        print("[job] Job Object 安装失败（不影响使用）：%s" % _e, flush=True)
    import uvicorn

    # --preview（或 DFL_PREVIEW=1）：给「设计工作台」这类独立浏览器会话用。
    # 那个会话没有登录态、也没在本地同意过协议，页面会被协议门整块盖住，
    # 看不到真实界面。这个开关只做两件事：跳过协议门、把登录态当已登录；
    # 数据仍从本机真实后端读，改代码照样热更新。
    if "--preview" in sys.argv or os.environ.get("DFL_PREVIEW") == "1":
        os.environ["DFL_PREVIEW"] = "1"
        print("[preview] 预览模式：跳过协议门与登录校验，仅供本机画布查看", flush=True)

    _apply_flags(sys.argv[1:])

    from server.app import app as fastapi_app

    # --port N：固定端口（WebUI 模式给用户一个好记的地址；被占就退回自动选）
    port = None
    try:
        _i = sys.argv.index("--port")
        port = int(sys.argv[_i + 1])
    except Exception:
        port = None
    if port is None:
        port = _free_port()
    else:
        _s = socket.socket()
        try:
            _s.bind(("127.0.0.1", port))
            _s.close()
        except OSError:
            print("[webui] 端口 %d 被占用，改用自动选" % port, flush=True)
            port = _free_port()
        finally:
            try:
                _s.close()
            except Exception:
                pass
    os.environ["DFL_PORT"] = str(port)
    print("PORT=%d" % port, flush=True)
    _url = "http://127.0.0.1:%d/" % port
    if os.environ.get("DFL_LAUNCH_MODE") == "webui":
        print("[webui] 服务已启动，用浏览器打开：%s" % _url, flush=True)
        print("[webui] 这个窗口不要关；关掉窗口服务就停了（和 GUI 模式的联动退出不同）", flush=True)
    if os.environ.get("DFL_OPEN_BROWSER") == "1":
        import threading as _th, webbrowser as _wb
        _th.Timer(1.5, lambda: _wb.open(_url)).start()
        print("[webui] 已自动打开浏览器", flush=True)

    # 上次开着远程访问的话，这次启动自动恢复（失败静默跳过）
    try:
        from server.app import _remote_boot
        _remote_boot()
    except Exception:
        pass

    # ★ 声明「接下来这个 lifespan 是主」，供 runctl._shutdown_cleanup 判定。
    #
    # 以前那边用的是「第一个进 shutdown 的赢」，但 /api/remote 打开远程访问时会拿
    # 同一个 FastAPI app 再起一个 uvicorn.Server —— 用户先在设置里关掉远程访问，
    # 那次 shutdown 就成了「第一个」，它会把正在跑的训练杀掉（用户没点停止）；
    # 等主 server 真退出时闸门已置位，反而跳过清理，训练变孤儿。
    try:
        from server._common import runctl as _runctl
        _runctl.mark_main_lifespan()
    except Exception as _e:
        print("[train] mark_main_lifespan 失败（退出时可能收不干净）：%s" % _e, flush=True)

    uvicorn.run(fastapi_app, host="127.0.0.1", port=port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
