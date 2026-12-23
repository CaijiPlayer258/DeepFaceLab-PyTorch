#!/usr/bin/env python
"""
PTH / NPY → DFM (ONNX) 导出工具。
支持 SAEHD / DeepFakeLarge / LIAELarge / XSeg / XSegLite 架构。

用法:
    python tools/migrate/export_dfm.py --model SAEHD --model-dir workspace/model
    python tools/migrate/export_dfm.py --model DeepFakeLarge --model-dir workspace/model/DeepFakeLarge
"""
import os, sys, warnings, threading, time, pickle
from pathlib import Path

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
# 这个脚本从 app/engine/tools/ 搬到了 app/tools/migrate/，parent.parent 变成了 app/tools，
# 于是 `from core.interact import ...` 直接 ModuleNotFoundError: No module named 'core'
# （导出 dfm 一律退出码 1 就是这个）。引擎的包在 app/engine 下，两个目录都要在 sys.path 里。
_APP = Path(__file__).resolve().parents[2]        # app/
sys.path.insert(0, str(_APP / 'engine'))          # core / models / mainscripts
sys.path.insert(0, str(_APP))                     # app.* 下的辅助包
sys.path.insert(0, str(_APP / 'tools'))           # 同目录的兄弟脚本

warnings.filterwarnings('ignore',
    message=r'Constant folding - Only steps=1 can be constant folded.*onnx::Slice.*',
    category=UserWarning,
)


def _silent(*args, **kwargs):
    """Suppress all io.log_info during model loading."""
    pass


def _spinner_until(flag_ref, text, out_file, sub_texts=None):
    """Show spinner while flag_ref[0] is False. Optionally cycle sub_texts."""
    chars = '/-\\|'
    i = 0
    while not flag_ref[0]:
        sub = sub_texts[min(i // 8, len(sub_texts) - 1)] if sub_texts else ''
        if sub:
            out_file.write(f'\r{text} {sub} {chars[i % 4]}  ')
        else:
            out_file.write(f'\r{text} {chars[i % 4]}  ')
        out_file.flush()
        i += 1
        time.sleep(0.12)


def export(model_class_name: str, saved_models_path: str, force_model_name: str = None):
    """Load model and export to ONNX (.dfm)."""
    from core.interact import interact as io

    os.environ['DFL_SILENT_INPUT'] = '1'

    # 需要先转的模块：**逐个比**，不是「目录里有一个 .pth 就整体跳过」。
    # 以前的条件是 `not _pth_glob and _npy_glob`：只要有一个 .pth 就不转，
    # 于是「encoder 转出来了、解码器全炸掉」这种半套权重的状态会被直接拿去导出 ——
    # Saveable 对缺文件只打一行 [WARN] 然后随机初始化（Saveable.py:265），
    # export_dfm() 照样写出一个 .dfm，界面显示成功，实际那几层是随机的废模型。
    if force_model_name:
        # 统一成**单后缀**：调用方可能传 DF-UDT416，也可能传 DF-UDT416_SAEHD。
        # 以前直接拼 f'{force_model_name}_{model_class_name}'，传进来已带后缀时
        # 就变成 DF-UDT416_SAEHD_SAEHD_*.pth —— glob 和 dat 路径全都对不上，
        # 「权重齐不齐」的检查因此形同虚设（这次就是这么漏过去的）。
        _stem = str(force_model_name)
        _suf = '_' + model_class_name
        if _stem.endswith(_suf):
            _stem = _stem[: -len(_suf)]
        _pre = f'{_stem}_{model_class_name}'
        _base = Path(saved_models_path)
        _MODS = ("encoder", "inter", "inter_AB", "inter_B", "decoder",
                 "decoder_src", "decoder_dst", "decoder_mask")
        _need = [m for m in _MODS
                 if (_base / f'{_pre}_{m}.npy').exists()
                 and not (_base / f'{_pre}_{m}.pth').exists()]
        if _need:
            sys.__stdout__.write('[1] 转换 %s（缺 %d 个模块：%s）\n'
                                 % (force_model_name, len(_need), ", ".join(_need)))
            sys.__stdout__.flush()
            convert_npy_to_pth(model_class_name, saved_models_path, force_model_name)
        # 转完再确认一遍：还是缺就直接失败，别让它导出一个随机初始化的 dfm。
        # 期望哪些模块**以 .dat 的 archi 为准** —— .npy 转完就被 model.save()
        # 归档进 old/ 了，那时「有没有 npy」什么都证不了，只能靠架构判断：
        #   df   -> encoder / inter / decoder_src / decoder_dst
        #   liae -> encoder / inter_AB / inter_B / decoder
        _expect = ()
        try:
            import pickle as _pk
            _dat = _base / f'{_pre}_data.dat'
            if _dat.exists():
                _cfg = _pk.loads(_dat.read_bytes())
                _archi = str((_cfg.get('options') or {}).get('archi')
                             or (_cfg.get('options') or {}).get('archi_type') or '').lower()
                if 'liae' in _archi:
                    _expect = ("encoder", "inter_AB", "inter_B", "decoder")
                elif 'df' in _archi:
                    _expect = ("encoder", "inter", "decoder_src", "decoder_dst")
        except Exception:
            _expect = ()
        _lost = [m for m in _expect if not (_base / f'{_pre}_{m}.pth').exists()]
        if _lost:
            raise RuntimeError('权重不齐，拒绝导出（缺 %s）——先到「模型转换」补齐，'
                               '否则导出的 dfm 里这几层是随机初始化的'
                               % ", ".join(_lost))


    print("[stage] load", flush=True)          # 读配置、建模型
    # Ensure iter >= 1 to skip first-run setup
    if force_model_name:
        dat_path = Path(saved_models_path) / f'{force_model_name}_{model_class_name}_data.dat'
        if dat_path.exists():
            try:
                data = pickle.loads(dat_path.read_bytes())
                if data.get('iter', 0) == 0:
                    data['iter'] = 1
                    dat_path.write_bytes(pickle.dumps(data))
            except Exception:
                pass

    # Silence model output
    import models as _models
    _orig_log = io.log_info
    io.log_info = _silent
    _orig_stderr = sys.stderr
    sys.stderr = open(os.devnull, 'w')
    _orig_stdout = sys.stdout
    sys.stdout = open(os.devnull, 'w')

    # Phase 1: load model with spinner that cycles module names
    _spin = [True]
    _mods = ['encoder', 'inter', 'decoder', 'decoder_src', 'decoder_dst']
    _t = threading.Thread(target=_spinner_until,
                          args=(_spin, 'loading', _orig_stdout, _mods), daemon=True)
    _t.start()
    try:
        _load_kw = dict(
            is_exporting=True,
            saved_models_path=Path(saved_models_path),
            cpu_only=True,
            silent_start=True,
        )
        if force_model_name:
            _suffix = f"_{model_class_name}"
            if force_model_name.endswith(_suffix):
                _load_kw['force_model_name'] = force_model_name
            else:
                _load_kw['force_model_name'] = f"{force_model_name}{_suffix}"
        model = _models.import_model(model_class_name)(**_load_kw)
    finally:
        _spin[0] = False
        io.log_info = _orig_log
        sys.stderr = _orig_stderr
        sys.stdout = _orig_stdout
    _t.join(0.3)
    # Strip model class suffix from name for cleaner export filename
    for _suffix in ['_SAEHD', '_PIA', '_DeepFakeLarge', '_LIAELarge', '_XSeg', '_XSegLite']:
        if model.model_name.endswith(_suffix):
            model.model_name = model.model_name[:-len(_suffix)]
            break
    # Overwrite spinner line, then print modules in tree style
    _orig_stdout.write('\r                              \r')
    _mods_found = [m for m in ['encoder', 'inter', 'inter_B', 'inter_AB', 'decoder',
                               'decoder_src', 'decoder_dst', 'decoder_mask'] if hasattr(model, m)]
    for idx, _m in enumerate(_mods_found):
        _pfx = '├' if idx < len(_mods_found) - 1 else '└'
        _orig_stdout.write(f'{_pfx} {_m}: loaded\n')
        _orig_stdout.flush()
        time.sleep(0.12)
    _orig_stdout.write('└ model loaded\n')
    _orig_stdout.flush()

    # Phase 2: export ONNX with spinner
    done = [False]
    t2 = threading.Thread(target=_spinner_until, args=(done, 'exporting', _orig_stdout), daemon=True)
    t2.start()
    _orig_stdout.write("[stage] pack\n")   # 组装 ONNX 图（必须写 orig，下面 stdout 被换掉了）
    _orig_stdout.flush()
    try:
        sys.stdout = open(os.devnull, 'w')
        model.export_dfm()
    finally:
        done[0] = True
        sys.stdout = _orig_stdout
    t2.join(0.3)

    _orig_stdout.write("[stage] write\n")  # 写 .dfm / 改名
    _orig_stdout.flush()
    # Rename exported .dfm: New416_model.dfm → New416.dfm
    out_path = ''
    try:
        base = Path(saved_models_path)
        dfm_files = list(base.glob('*.dfm'))
        if dfm_files:
            f = max(dfm_files, key=lambda x: x.stat().st_mtime)  # most recent
            if f.stem.endswith('_model'):
                new_name = f.stem[:-6] + '.dfm'
                _dest = base / new_name
                # Windows 上 Path.rename 在**目标已存在**时抛 FileExistsError（不是覆盖）。
                # 以前这里直接 rename：同一个模型导第二次就失败，旧的 <name>.dfm 和新的
                # <name>_model.dfm 一起留在目录里，界面上看着像「两个模型」。
                # 用 os.replace：原子替换，Posix 和 Windows 都覆盖。
                import os as _os
                _os.replace(str(f), str(_dest))
                out_path = str(_dest)
            else:
                out_path = str(f)
        if not out_path:
            out_path = '(not found)'
    except Exception as e:
        out_path = f'(error: {e})'

    _orig_stdout.write(f'\r[OK] {out_path}\n')
    _orig_stdout.flush()


def convert_npy_to_pth(model_class_name: str, saved_models_path: str, force_model_name: str = None):
    """加载 .npy 权重并保存为 .pth（抑制模型摘要，仅显示模块树）"""

    from core.interact import interact as io
    import models

    _orig_log = io.log_info
    io.log_info = _silent
    # 重定向 OS 级 stdin 阻止交互输入回显
    _orig_stdin_fd = os.dup(0)
    _null_fd = os.open(os.devnull, os.O_RDONLY)
    os.dup2(_null_fd, 0)

    _kw = dict(
        is_exporting=True,
        saved_models_path=Path(saved_models_path),
        cpu_only=True,
        silent_start=True,
    )
    if force_model_name:
        # 避免双后缀：force_model_name 可能已包含 _SAEHD
        _suffix = f"_{model_class_name}"
        if force_model_name.endswith(_suffix):
            _full_name = force_model_name
        else:
            _full_name = f"{force_model_name}{_suffix}"
        _kw['force_model_name'] = _full_name
    model = models.import_model(model_class_name)(**_kw)

    # 检测是否加载了已有配置，如果没有则尝试从 old/ 恢复
    if model.iter == 0 or 'resolution' not in model.options:
        _old_dir = Path(saved_models_path) / "old"
        _dat_stem = f"{_kw['force_model_name']}_data.dat"
        _old_dat = _old_dir / _dat_stem
        _cur_dat = Path(saved_models_path) / _dat_stem
        if _old_dat.exists():
            import shutil
            shutil.copy2(str(_old_dat), str(_cur_dat))
            print(f"[restored] 已从 old/{_dat_stem} 恢复模型配置", flush=True)
            # 重新加载模型
            model = models.import_model(model_class_name)(**_kw)
        else:
            print(f"[WARNING] 未找到模型配置（{_dat_stem}），请手动从备份恢复", flush=True)

    io.log_info = _orig_log

    # 加载失败必须在这里炸掉：_load_tf_weights 遇到形状不符/名字对不上会
    # 打一行 [WARN] 然后 return False，模型带着**随机初始化**的权重继续跑，
    # model.save() 照样写出一套 .pth —— 看起来转换成功，其实是废的。
    _miss = []
    for _m in ('encoder', 'inter', 'inter_AB', 'inter_B', 'decoder',
               'decoder_src', 'decoder_dst'):
        _obj = getattr(model, _m, None)
        _res = getattr(_obj, 'last_load_result', None) if _obj is not None else None
        if _res is not None and not getattr(_res, 'ok', True):
            _miss.append("%s: %s %s" % (_m, getattr(_res, 'reason', '?'),
                                          str(getattr(_res, 'detail', ''))[:160]))
        # 加载成功但**随后被判损坏并 reset** 的情况：last_load_result 还是 ok=True，
        # 不查 load_event 就漏了 —— 转换会「成功」写出一份随机初始化的权重。
        _ev = getattr(_obj, 'load_event', None) if _obj is not None else None
        if _ev is not None:
            _miss.append("%s: 加载后被判损坏并重置（%s）" % (
                _m, str(_ev.get('detail') or _ev.get('reason') or '')[:140]))
    if _miss:
        raise RuntimeError("TF 权重没能全部对上：" + " | ".join(_miss[:3]))

    # 显示模块树
    _mods = [m for m in ['encoder', 'inter', 'inter_B', 'inter_AB', 'decoder',
                         'decoder_src', 'decoder_dst', 'decoder_mask'] if hasattr(model, m)]
    for i, _m in enumerate(_mods):
        _pfx = '├' if i < len(_mods) - 1 else '└'
        print(f'{_pfx} {_m}: .npy → .pth')
    print('└ model: .npy → .pth')

    model.save()
    print(f'[OK] {model_class_name} .npy → .pth 转换完成')
    os.dup2(_orig_stdin_fd, 0)
    os.close(_null_fd)
    os.close(_orig_stdin_fd)


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description='PTH / NPY → DFM (ONNX) 导出')
    p.add_argument('--model', required=True, dest='model_name', help='模型类型 (SAEHD, DeepFakeLarge, LIAELarge, XSeg, XSegLite)')
    p.add_argument('--model-dir', required=True, dest='model_dir', help='模型保存目录')
    p.add_argument('--force-name', default=None, dest='force_name', help='强制模型名称（可选）')

    args = p.parse_args()
    export(args.model_name, args.model_dir, args.force_name)
