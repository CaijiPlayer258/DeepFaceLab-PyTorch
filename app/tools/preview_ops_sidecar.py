# -*- coding: utf-8 -*-
"""预览右键菜单的数据集操作 sidecar（临时桥）。

为什么有它：WebUI 服务进程（serve.py）在加入 /api/train/preview/{reveal,exclude,restore}
之前就已经启动了，而训练子进程绑在它的 Job Object 里（主进程退出会连带杀掉训练），
不能重启。前端调同源路由拿到 404 时会退到这里（127.0.0.1:8763）。
主服务下次重启后同源新路由直接生效，这个 sidecar 就可以停掉。
"""
import json
import os
import pickle
import shutil
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WS = ROOT / "workspace"
MODEL_DIR = WS / "model"
PORT = int(os.environ.get("DFL_PREVIEW_OPS_PORT", "8763"))


def _model_dat(name):
    if not name:
        return None
    cands = sorted(MODEL_DIR.glob(name + "_*_data.dat"))
    return cands[0] if cands else None


def _ds_dir(name, side):
    if side not in ("src", "dst"):
        raise ValueError("side 只能是 src / dst")
    dat = _model_dat(name)
    if dat is None:
        raise LookupError("找不到模型 " + str(name or "?"))
    opts = pickle.loads(dat.read_bytes()).get("options") or {}
    raw = str(opts.get(side) or "").strip() or ("data_%s/aligned" % side)
    p = Path(raw.replace("\\", "/"))
    if not p.is_absolute():
        for base in (WS, WS.parent):
            cand = base / p
            if cand.is_dir():
                return cand
        p = WS / p
    return p


def _safe(file):
    f = str(file or "").strip()
    if not f or "/" in f or "\\" in f or ":" in f or f in (".", "..") or "\x00" in f:
        raise ValueError("文件名不合法")
    return f


def _do_reveal(body):
    d = _ds_dir(str(body.get("name") or ""), str(body.get("side") or ""))
    file = _safe(body.get("file"))
    target = next((p for p in (d / file, d / "_excluded" / file) if p.exists()), None)
    if target is None:
        raise LookupError("找不到文件：" + file)
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    if sys.platform.startswith("win"):
        subprocess.Popen(["explorer", "/select," + str(target)], creationflags=flags)
    elif sys.platform == "darwin":
        subprocess.Popen(["open", "-R", str(target)])
    else:
        subprocess.Popen(["xdg-open", str(target.parent)])
    return {"ok": True, "path": str(target)}


def _do_exclude(body):
    d = _ds_dir(str(body.get("name") or ""), str(body.get("side") or ""))
    file = _safe(body.get("file"))
    src_p, dst_dir, dst_p = d / file, d / "_excluded", d / "_excluded" / file
    if not src_p.exists():
        if dst_p.exists():
            return {"ok": True, "file": file, "already": True}
        raise LookupError("找不到文件：" + file)
    dst_dir.mkdir(parents=True, exist_ok=True)
    if dst_p.exists():
        dst_p = dst_dir / (Path(file).stem + "." + str(int(time.time())) + Path(file).suffix)
    try:
        os.replace(str(src_p), str(dst_p))
    except OSError:
        shutil.move(str(src_p), str(dst_p))
    return {"ok": True, "file": file, "moved_to": str(dst_p)}


def _do_restore(body):
    d = _ds_dir(str(body.get("name") or ""), str(body.get("side") or ""))
    file = _safe(body.get("file"))
    src_p, dst_p = d / "_excluded" / file, d / file
    if not src_p.exists():
        if dst_p.exists():
            return {"ok": True, "file": file, "already": True}
        raise LookupError("找不到被排除的文件：" + file)
    if dst_p.exists():
        raise FileExistsError("数据集里已经有同名文件：" + file)
    try:
        os.replace(str(src_p), str(dst_p))
    except OSError:
        shutil.move(str(src_p), str(dst_p))
    return {"ok": True, "file": file}


ACTIONS = {
    "/api/train/preview/reveal": _do_reveal,
    "/api/train/preview/exclude": _do_exclude,
    "/api/train/preview/restore": _do_restore,
}


class H(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "content-type")
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.send_header("Cache-Control", "no-store")

    def _json(self, code, obj):
        b = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self._cors()
        self.end_headers()
        self.wfile.write(b)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Content-Length", "0")
        self._cors()
        self.end_headers()

    def do_POST(self):
        path = self.path.split("?")[0]
        fn = ACTIONS.get(path)
        if fn is None:
            self._json(404, {"detail": "Not Found"})
            return
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
        except Exception:
            self._json(400, {"detail": "bad json"})
            return
        try:
            self._json(200, fn(body))
        except LookupError as e:
            self._json(404, {"detail": str(e)})
        except ValueError as e:
            self._json(400, {"detail": str(e)})
        except FileExistsError as e:
            self._json(409, {"detail": str(e)})
        except Exception as e:
            self._json(500, {"detail": str(e)[:160]})


if __name__ == "__main__":
    print("preview ops sidecar on http://127.0.0.1:%d (model dir: %s)" % (PORT, MODEL_DIR), flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
