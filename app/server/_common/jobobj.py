"""Windows Job Object：把本进程绑进 KILL_ON_JOB_CLOSE 的 Job。

为什么需要：

serve.py 拉起的所有子进程（训练 _dfl_train.py、导出 export_dfm.py、预览
preview_worker、遮罩 mask_worker、合成 _merge_runner.py、TRT trt_build.py、
faceid）都是 subprocess.Popen。Windows 上父进程死掉**不会**带走子进程，而：

  · 优雅退出（Ctrl+C）→ uvicorn 的 lifespan shutdown + atexit 只收了一部分；
  · 非优雅退出（关终端 / 任务管理器结束 python.exe / Electron 被强杀）
    → lifespan 和 atexit **都不跑**，全部留下。

而这些子进程各自占着几百 MB 到几 GB 显存，一直挂着直到用户手动 taskkill ——
下次开训就分配不到显存，表现是「点了开始训练起不来」。

绑进 Job 后：本进程一死（任何死法，包括 TerminateProcess），Job 句柄随之关闭，
内核顺手把整棵树杀掉。这是唯一能覆盖「非优雅退出」的机制 —— 信号和 atexit 都
做不到，因为 TerminateProcess 不给进程任何执行机会。

和 _merge_runner.py 里那份实现是同一种做法（那边是独立解释器的脚本，没法共用）。
"""
from __future__ import annotations

import os

_JOB = None


def install(on_duplicate_fail: str = "") -> bool:
    """把当前进程绑进 Job。成功返回 True。

    注意：这会让本进程的**所有后代**都属于这个 Job，Job 关闭时一起被杀 ——
    正是我们要的。但也意味着不能拿它当「只杀某个子进程」的手段。

    返回 False 的情况（都退回原有的 taskkill / atexit 路径，不会更糟）：
      · 非 Windows
      · CreateJobObject / SetInformationJobObject 失败
      · 本进程已经在别的 Job 里且该 Job 不允许嵌套（Win7 及更早）
    """
    global _JOB
    if _JOB is not None:
        return True
    if os.name != "nt":
        return False
    try:
        import ctypes
        from ctypes import wintypes as _wt

        class _IO_COUNTERS(ctypes.Structure):
            _fields_ = [("ReadOperationCount", ctypes.c_uint64),
                        ("WriteOperationCount", ctypes.c_uint64),
                        ("OtherOperationCount", ctypes.c_uint64),
                        ("ReadTransferCount", ctypes.c_uint64),
                        ("WriteTransferCount", ctypes.c_uint64),
                        ("OtherTransferCount", ctypes.c_uint64)]

        class _BASIC_LIMIT(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64),
                        ("PerJobUserTimeLimit", ctypes.c_int64),
                        ("LimitFlags", _wt.DWORD),
                        ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t),
                        ("ActiveProcessLimit", _wt.DWORD),
                        ("Affinity", ctypes.c_size_t),
                        ("PriorityClass", _wt.DWORD),
                        ("SchedulingClass", _wt.DWORD)]

        class _EXT_LIMIT(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", _BASIC_LIMIT),
                        ("IoInfo", _IO_COUNTERS),
                        ("ProcessMemoryLimit", ctypes.c_size_t),
                        ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t),
                        ("PeakJobMemoryUsed", ctypes.c_size_t)]

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.restype = _wt.HANDLE
        k32.CreateJobObjectW.argtypes = (_wt.LPVOID, _wt.LPCWSTR)
        k32.SetInformationJobObject.restype = _wt.BOOL
        k32.SetInformationJobObject.argtypes = (_wt.HANDLE, ctypes.c_int, _wt.LPVOID, _wt.DWORD)
        k32.AssignProcessToJobObject.restype = _wt.BOOL
        k32.AssignProcessToJobObject.argtypes = (_wt.HANDLE, _wt.HANDLE)
        k32.GetCurrentProcess.restype = _wt.HANDLE

        job = k32.CreateJobObjectW(None, None)
        if not job:
            return False
        info = _EXT_LIMIT()
        # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
        info.BasicLimitInformation.LimitFlags = 0x2000
        if not k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
            return False
        if not k32.AssignProcessToJobObject(job, k32.GetCurrentProcess()):
            return False
        _JOB = job          # 故意不关句柄：进程活着它就得活着
        return True
    except Exception:
        return False