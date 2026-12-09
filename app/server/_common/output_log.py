"""把后端的 stdout / stderr 留住，供界面「输出」页回显。

为什么要它：训练/提取/合成出问题时，用户手上只有一张截图，而我们能看到的
只有 Electron 写的那份 `_electron_backend.log`（而且 desktop/main.js:29 每次
启动都用 "w" 截断）。于是在「你说有问题、我看不到日志」之间来回猜。

这里在进程内装一个 tee：
  · 内存里留最近 N 行（环形），`/api/output/tail` 按行号增量取；
  · 同时追加到 `_server_output.log`（超过 MAX_FILE 就轮转一次），重启也能查。

**不能再往 stdout 写任何东西** —— write() 里 print 会无限递归。所有意外都吞掉：
日志采集本身绝不能影响正常功能。
"""
from __future__ import annotations

import collections
import io
import os
import sys
import threading
import time
from pathlib import Path

MAX_LINES = 6000          # 内存里留多少行
MAX_FILE = 8 * 1024 * 1024  # 落盘超过这个大小就轮转
_FILE = None
_lock = threading.RLock()   # RLock：write 内部要嵌套（原流 + 环形缓冲 + 落盘）
_buf: "collections.deque" = collections.deque(maxlen=MAX_LINES)
_seq = 0                  # 累计行号（环形淘汰后仍然连续，前端靠它做增量）
_installed = False


def _path() -> Path:
    global _FILE
    if _FILE is None:
        root = Path(__file__).resolve().parents[2]      # app/
        _FILE = root.parent / "_server_output.log"      # 项目根，和 _electron_backend.log 并排
    return _FILE


def _append_file(text: str) -> None:
    p = _path()
    try:
        if p.exists() and p.stat().st_size > MAX_FILE:
            os.replace(str(p), str(p) + ".1")
    except Exception:
        pass
    try:
        with open(p, "a", encoding="utf-8", errors="replace") as f:
            f.write(text)
    except Exception:
        pass


class _Tee(io.TextIOBase):
    """写一份到原流，同时记进环形缓冲 + 落盘。"""

    def __init__(self, stream):
        self._s = stream

    def flush(self):
        # ★ 必须转发。以前 _Tee 没有 flush()，于是 print(..., flush=True) 调到的是
        # io.TextIOBase.flush()（空实现），**原流一个字节都没被 flush** ——
        # 输出滞留在 Electron 的 pipe 缓冲里，_electron_backend.log 只剩半截日志。
        # 表现就是「明明打了日志，文件里搜不到」。
        try:
            if self._s is not None:
                self._s.flush()
        except Exception:
            pass

    def write(self, s):                                     # noqa: D401
        if not s:
            return 0
        # ★ **整段持锁**。以前只有 _buf.append 那一小段在锁里，写原流这一步是裸的，
        #   于是多线程同时 print 会交错 —— 用户那份日志里就出现过两条撕裂行：
        #     L51942 `\ufffd没有一档塞得进预算）（可用 206 MB）`
        #     L52013 `)）+ 可回收 0 MB`
        #   （前者丢了行首、后者只剩个尾巴，两条旁边还有内容重复的行）。
        #   锁换成 RLock 是因为下面 _append_file 也要进同一把锁。
        global _seq
        with _lock:
            self._write_locked(s)
        return len(s)

    def _write_locked(self, s):
        global _seq                  # ← 必须在这里也声明：拆成两个方法后它成了局部名，
                                     #   `_seq += 1` 会抛 UnboundLocalError，被下面的
                                     #   except 吞掉 —— 表现是「一行都不进缓冲、也不落盘」。
        try:
            if self._s is not None:
                self._s.write(s)
                self._s.flush()      # 每行都推出去：这些日志是给排障用的，不能攒
        except Exception:
            pass
        try:
            # 只按 \n 断行：4.0 大量用 print(end='\r') 原地刷新，splitlines() 会把
            # 那些 \r 也当换行，界面上一半是空行。行尾的 \r 顺手剥掉。
            lines = [ln.rstrip("\r") for ln in s.split("\n")]
            while lines and lines[-1] == "":
                lines.pop()
            if not lines:
                return len(s)
            for ln in lines:
                _seq += 1
                _buf.append((_seq, ln))
            _append_file(s if s.endswith("\n") else s + "\n")
        except Exception:
            pass
        return len(s)


    @property
    def encoding(self):
        return "utf-8"

    def fileno(self):
        if self._s is None:
            raise OSError("no fileno")
        return self._s.fileno()


def install():
    """在 serve.py 启动时调一次。重复调用安全。"""
    global _installed
    if _installed:
        return
    _installed = True
    try:
        if not isinstance(sys.stdout, _Tee):
            sys.stdout = _Tee(sys.stdout)
        if not isinstance(sys.stderr, _Tee):
            sys.stderr = _Tee(sys.stderr)
    except Exception:
        pass
    # 每次启动**覆盖**这份日志（不是轮转、不是删除）—— 用户要的是「这次启动从零开始」，
    # 但文件必须一直在，别出现「突然找不到日志文件」的情况。截断即可：
    # 不生成 .1、不 unlink，文件原地清空，随后 _append_file 继续往后写。
    try:
        p = _path()
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8", errors="replace"):
            pass                    # 打开即截断，内容归零
    except Exception:
        pass
    try:
        _append_file("===== serve 启动 %s =====\n"
                     % time.strftime("%Y-%m-%d %H:%M:%S"))
    except Exception:
        pass

def push(text: str) -> None:
    """外部往回显里塞一行（训练进程的 stdout 走这条）。

    为什么需要：训练进程是独立子进程，它的 stdout 由 runctl 用 PIPE 逐行读走，
    根本不经过本模块对 sys.stdout 装的 tee —— 于是「输出」页只能看到 serve 自己的
    日志，看不到训练在跑什么。训练出问题时用户手上还是没有可看的东西。

    和 write() 走同一份环形缓冲 + 同一个落盘文件，所以前端不需要改：
    /api/output/tail 按 seq 增量取，两条来源自然合并成一条时间线。
    """
    global _seq
    try:
        if not text:
            return
        line = str(text).rstrip("\r\n")
        with _lock:
            _seq += 1
            _buf.append((_seq, line))
        _append_file(line + "\n")
    except Exception:
        pass


def tail(since: int = 0, limit: int = 3000) -> dict:
    """返回 since 之后的行。since=0 表示「给我最后 limit 行」。

    seq 是**累计行号**，环形淘汰不影响它，所以前端拿最后一条的 seq 当下次的 since
    就能稳定做增量，不需要 diff 内容。
    """
    with _lock:
        rows = list(_buf)
    total = _seq
    if since and since > 0:
        rows = [r for r in rows if r[0] > since]
    if limit and len(rows) > limit:
        rows = rows[-limit:]
    return {
        "total": total,
        "lines": [{"n": n, "s": s} for n, s in rows],
        "file": str(_path()),
        "max_lines": MAX_LINES,
    }


def clear() -> None:
    with _lock:
        _buf.clear()
