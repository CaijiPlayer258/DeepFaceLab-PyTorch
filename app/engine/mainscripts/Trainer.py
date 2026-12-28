import os
import sys
import traceback
import queue
import threading
import time
import numpy as np
import itertools
from pathlib import Path
from core import pathex
from core import imagelib
from core.imagelib.text import _get_pil_font
import cv2
import models
from core.interact import interact as io


def _make_chaotic_diffusion(shape, t):
    """FBM 体积云烟雾背景（H,W,3）float [0,1]。"""
    h, w = shape[:2]
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
    xx_n = xx.astype(np.float32) / max(w, 1)
    yy_n = yy.astype(np.float32) / max(h, 1)

    v = np.zeros((h, w), dtype=np.float32)
    amp = 1.0
    freq = 1.0
    n_octaves = 6
    for o in range(n_octaves):
        a = t * (0.020 + o * 0.010)
        cos_a = np.cos(a)
        sin_a = np.sin(a)
        xr = xx_n * cos_a + yy_n * sin_a
        yr = -xx_n * sin_a + yy_n * cos_a

        n = np.sin(xr * freq * 3.0 + t * (0.10 + o * 0.020))
        n += np.cos(yr * freq * 3.0 + t * (0.08 + o * 0.015))
        n += np.sin((xr + yr * 0.7) * freq * 2.5 + t * (0.12 + o * 0.012))
        n /= 3.0
        v += n * amp
        amp *= 0.50
        freq *= 2.0

    v = v / (2.0 - 0.5 ** (n_octaves - 1)) + 0.5
    v = np.clip(v, 0, 1)
    v = v * v * (3 - 2 * v)
    bg = 0.01 + v * 0.70
    return np.stack([bg] * 3, axis=-1).astype(np.float32)


def _draw_dynamic_text(cell, text, iter_val, position='bottom'):
    """在 cell (H,W,3) float [0,1] 上绘制动态蓝紫渐变文字，原地修改。
    position='bottom' 底左，'top' 顶左。渐变色沿 45°（左上→右下）随时间流动。

    === 这里是 CV2 预览窗口渐变文字的来源 ===
    不是 WebUI，不是 ModelBase，不是 onGetPreview。
    调用点：① Trainer 主循环 cv2 窗口显示 ② WebUI 预览图 JPEG 编码前烘焙。
    PIL 渲染 + 45° 渐变 + time.time() 驱动流动动画。
    """
    if not text:
        return
    h, w = cell.shape[:2]
    font_size = max(10, h // 25)
    pil_font = _get_pil_font(None, font_size)

    from PIL import Image, ImageDraw
    tmp = Image.new('RGB', (1, 1))
    bbox = ImageDraw.Draw(tmp).textbbox((0, 0), text, font=pil_font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]

    pad_x, pad_y = 3, 8
    if position == 'top':
        tx, ty = pad_x, pad_y
    else:
        tx, ty = pad_x, h - th - pad_y

    mask = Image.new('L', (w, h), 0)
    ImageDraw.Draw(mask).text((tx, ty), text, font=pil_font, fill=255)
    mask_np = np.asarray(mask, dtype=np.float32) / 255.0

    # 45° 梯度（相对于文字包围盒）
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
    d = ((xx - tx) + (yy - ty)).astype(np.float32) / max(1, tw + th)
    d = np.clip(d, 0, 1)

    t = (iter_val or 0) * 2.0

    hue = 0.62 + d * 0.23 + np.sin(t + d * np.pi * 2) * 0.04
    sat = 0.85 + np.sin(t * 0.7 + d) * 0.15
    val = 0.75 + np.sin(t * 0.5 + d * 1.5) * 0.25

    hsv_h = hue % 1.0
    hi = (hsv_h * 6).astype(np.int32) % 6
    f = hsv_h * 6 - np.floor(hsv_h * 6)
    p = val * (1.0 - sat)
    q = val * (1.0 - f * sat)
    t_ = val * (1.0 - (1.0 - f) * sat)

    r = np.select([hi==0, hi==1, hi==2, hi==3, hi==4, hi==5],
                  [val, q, p, p, t_, val])
    g = np.select([hi==0, hi==1, hi==2, hi==3, hi==4, hi==5],
                  [t_, val, val, q, p, p])
    b = np.select([hi==0, hi==1, hi==2, hi==3, hi==4, hi==5],
                  [p, p, t_, val, val, q])

    for c_idx, color in enumerate([b, g, r]):
        cell[:, :, c_idx] = np.where(mask_np > 0, color, cell[:, :, c_idx])

def _opt_int(model, key, default):
    """从 model.options 安全取整数。

    `.get(key, default)` 在「key 存在但值是 None」时返回的是 None，不是 default ——
    前端把空值当 null 发过来就会踩这个坑。`int(None)` 抛 TypeError，而主训练循环的
    `except Exception` 会把它当成「训练异常」→ 保存后退出。表现就是「练一会自己停了」。
    """
    try:
        v = model.options.get(key, default)
    except Exception:                                      # noqa: BLE001
        return int(default)
    if v is None:
        return int(default)
    try:
        return int(v)
    except (TypeError, ValueError):
        return int(default)


def _loss_row_text(model, row):
    """一行 loss 值 -> 「列名 数值」串，跳过恒 0 的列。

    以前日志是 18 个 [0.0000] 连排、一个标签都没有，根本看不出哪列是哪个。
    列名来自 onTrainOneIter 返回的 (name, value)，ModelBase.train_one_iter 记在
    model.loss_names 上；老模型没这个表时退回原来的 [%.4f] 写法。
    """
    try:
        names = list(getattr(model, 'loss_names', None) or [])
    except Exception:                                      # noqa: BLE001
        names = []
    vals = []
    for v in row:
        try:
            vals.append(float(v))
        except Exception:                                  # noqa: BLE001
            vals.append(0.0)
    if not names or len(names) < len(vals):
        return ''.join('[%.4f]' % v for v in vals)
    bits = []
    for i, v in enumerate(vals):
        nm = names[i]
        if nm.endswith('_loss'):
            nm = nm[:-5]
        # 头三列（src/dst/gan）总打；其余为 0 的（没开那项 loss）不打
        if i >= 3 and v == 0.0:
            continue
        bits.append('%s %.4f' % (nm, v))
    return ('  ' + ' | '.join(bits)) if bits else ''


def trainerThread (s2c, c2s, e,
                    model_class_name = None,
                    saved_models_path = None,
                    training_data_src_path = None,
                    training_data_dst_path = None,
                    pretraining_data_path = None,
                    pretrained_model_path = None,
                    no_preview=False,
                    force_model_name=None,
                    force_gpu_idxs=None,
                    cpu_only=None,
                    silent_start=False,
                    model_ready_event=None,
                    execute_programs = None,
                    max_iters: int = 0,
                    debug=False,
                    **kwargs):
    # 控制口：4.1 不再起 4.0 的 WebUI 页面，只保留同形状的 JSON 接口（预览/保存/退出/热更新）
    _webui_trainer = None
    try:
        import train_control as _webui_trainer
    except Exception:
        pass

    def _pid_alive(pid: int) -> bool:
        """判断 pid 是否还活着 —— 绝不用 os.kill(pid, 0)（Windows 上是投 Ctrl+C）。"""
        try:
            import psutil
            return psutil.pid_exists(pid)
        except Exception:
            pass
        try:
            import ctypes
            from ctypes import wintypes
            PROCESS_QUERY_LIMITED = 0x1000
            h = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED, False, int(pid))
            if not h:
                return False
            try:
                code = wintypes.DWORD()
                if not ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code)):
                    return False
                return code.value == 259       # STILL_ACTIVE
            finally:
                ctypes.windll.kernel32.CloseHandle(h)
        except Exception:
            return False


    # ── 进程互斥锁：防止同一模型目录被启动第二个训练进程 ──────
    _lock_file = Path(saved_models_path) / '.train.lock' if saved_models_path else None
    if _lock_file is not None:
        try:
            if _lock_file.exists():
                _pid_str = _lock_file.read_text().strip()
                if _pid_str:
                    _pid = int(_pid_str)
                    # **别用 os.kill(pid, 0) 当探活**：Windows 上它根本不是探测，
                    # CPython 会走 GenerateConsoleCtrlEvent(CTRL_C_EVENT=0, pid)，
                    # 等于往目标（以及自己所在的 console group）投一个 Ctrl+C。
                    # 实测：探测方当场吃 KeyboardInterrupt；被探测的那个训练收到
                    # KeyboardInterrupt（不是 Exception，trainerThread 的 except 抓不到）
                    # → 线程直接死 → 主线程仍卡在 e.wait() → 训练变成活僵尸。
                    if _pid_alive(_pid):
                        raise RuntimeError(
                            f"模型目录 {saved_models_path} 已被进程 PID={_pid} 锁定，"
                            f"无法启动第二个训练进程。请先关闭已有训练进程，"
                            f"或删除锁文件 {_lock_file}。"
                        )
            _lock_file.write_text(str(os.getpid()))
        except Exception as _lock_err:
            if '已被进程' in str(_lock_err):
                raise
            pass  # 非致命错误，继续启动
    # ── 锁结束 ──────────────────────────────────────────────
    def _lock_cleanup():
        try:
            if _lock_file and _lock_file.exists():
                _lock_file.unlink()
        except Exception:
            pass

    while True:
        try:
            start_time = time.time()

            if not training_data_src_path.exists():
                training_data_src_path.mkdir(exist_ok=True, parents=True)

            if not training_data_dst_path.exists():
                training_data_dst_path.mkdir(exist_ok=True, parents=True)

            if not saved_models_path.exists():
                saved_models_path.mkdir(exist_ok=True, parents=True)
                            
            model = models.import_model(model_class_name)(
                        is_training=True,
                        saved_models_path=saved_models_path,
                        training_data_src_path=training_data_src_path,
                        training_data_dst_path=training_data_dst_path,
                        pretraining_data_path=pretraining_data_path,
                        pretrained_model_path=pretrained_model_path,
                        no_preview=no_preview,
                        force_model_name=force_model_name,
                        force_gpu_idxs=force_gpu_idxs,
                        cpu_only=cpu_only,
                        silent_start=silent_start,
                        debug=debug)

            # Signal main() that model is loaded; WebUI can start now
            # (before sample loader initialization, so WebUI appears immediately)
            if model_ready_event is not None:
                model_ready_event.set()

            start_iter = model.get_iter()
            if max_iters is None:
                max_iters = 0
            try:
                max_iters = int(max_iters)
            except Exception:
                max_iters = 0

            is_reached_goal = model.is_reached_iter_goal()

            shared_state = { 'after_save' : False }
            loss_string = ""
            save_iter =  model.get_iter()
            def model_save():
                if not debug and not is_reached_goal:
                    # gc.collect() 留着（便宜、无害）；不要在保存前 torch.cuda.empty_cache()：
                    # 它把 caching allocator 的块全还给驱动，下一步再重新分配。显存本来就
                    # 贴着上限（8G 卡用 7.5G+，已溢出 ~480MB 到共享内存）时，重分配会落到
                    # 另一种「溢出多少」的布局 —— 之后一个 1000 步的保存周期速度就固定在
                    # 0.3s / 1.1s / 2.6s 某一档，看着像「跑一会儿就严重降速」。
                    import gc
                    gc.collect()
                    io.log_info ("正在保存……", end='\r')
                    model.save()
                    # 每次保存打一行显存账：allocated / reserved(缓存) / 驱动空闲。
                    # 运行中变慢时看这三项有没有慢慢涨（碎片或外部占用）→ 不用猜。
                    try:
                        import torch as _t
                        _al = _t.cuda.memory_allocated() / 1048576.0
                        _rs = _t.cuda.memory_reserved() / 1048576.0
                        try:
                            _fr, _tt = _t.cuda.mem_get_info()
                            _fr = _fr / 1048576.0; _tt = _tt / 1048576.0
                        except Exception:
                            _fr = _tt = 0.0
                        io.log_info("[vram] iter %d  已用 %.0fMB · 缓存 %.0fMB · 驱动空闲 %.0f/%.0fMB"
                                    % (model.get_iter(), _al, _rs, _fr, _tt))
                    except Exception:
                        pass
                    # 这里原本还有一次 _persist_model_options()：把整个 data.dat
                    # 再 pickle 回来、更新 options 再写一遍。model.save() 写的就是
                    # self.options，等于白读白写 100+MB；更糟的是它会把 data.dat 的
                    # mtime 改掉，让 data.dat 旁边的参数缓存（_data.dat.params）
                    # 指纹失配，下次启动又退回全量解析。已删除。
                    shared_state['after_save'] = True
                    
            def model_backup():
                if not debug and not is_reached_goal:
                    model.create_backup()
            # ★ 同一 iter 内预览输出是逐像素相同的（last_sample 不变），
            #   所以按 iter 缓存整个 payload，重复请求直接复用。
            #
            # 生成一次预览 = encoder + inter + 双解码器完整前向一次，
            # 416/bs2 实测让那一步多花 98 ms，256/ae320 是 161 ms。
            # 而前端：进训练页自动拉一次、失败每 6 秒重试最多 15 次、
            # 每点一次「刷新」再来一次 —— 同一 iter 内连点三次就白跑三次。
            _pv_cache = {'iter': -1, 'payload': None}

            def send_preview():
                if not debug:
                    _cur_it = model.get_iter()
                    if _pv_cache['payload'] is not None and _pv_cache['iter'] == _cur_it:
                        c2s.put(_pv_cache['payload'])
                        e.set()
                        return
                    previews = model.get_previews()
                    if not previews:
                        # 首次启动时训练还没跑满一轮，last_sample 可能是空的；
                        # sample_for_preview 在 initialize 里就生成好了，用它兜底，
                        # 否则新模型第一次开训要等到几十秒后才出图。
                        try:
                            previews = model.get_history_previews()
                        except Exception:
                            previews = []
                    n_samples_val = 0
                    n_cols_val = 5
                    if previews:
                        p_h, p_w = previews[0][1].shape[:2]
                        # Detect: assume square cells, n_cols = pw // (ph // 4_guess)
                        n_cols_guess = max(1, p_w // max(p_h // 4, 1))
                        if n_cols_guess <= 5:
                            n_cols_val = 5  # SAEHD compatibility
                        else:
                            n_cols_val = n_cols_guess
                        # n_samples from detected column count
                        cell_h = p_w // n_cols_val
                        n_samples_val = p_h // cell_h if cell_h > 0 else 0
                    # 模型自报的列数优先（随机偏色开启时会插入额外列，几何猜测可能不够准）
                    try:
                        _mp = getattr(model, 'last_preview_n_cols', None)
                        if _mp:
                            n_cols_val = int(_mp)
                            _cell = p_w // n_cols_val if n_cols_val > 0 else 0
                            n_samples_val = (p_h // _cell) if _cell > 0 else n_samples_val
                    except Exception:
                        pass
                    payload = {'op':'show', 'previews': previews, 'iter':model.get_iter(),
                               'loss_history': model.get_loss_history().copy(),
                               'n_samples': n_samples_val, 'n_cols': n_cols_val,
                               'col_spec': getattr(model, 'last_preview_col_spec', None),
                               'grade_name': getattr(model, 'last_preview_grade_name', None)}
                    if hasattr(model, 'last_filenames') and model.last_filenames:
                        payload['src_filenames'] = model.last_filenames[0] if len(model.last_filenames) > 0 else []
                        payload['dst_filenames'] = model.last_filenames[1] if len(model.last_filenames) > 1 else []
                    if model.loss_history:
                        last = model.loss_history[-1]
                        payload['src_loss'] = float(last[0]) if len(last) > 0 else 0.0
                        payload['dst_loss'] = float(last[1]) if len(last) > 1 else float(last[0])
                    # per-sample loss vectors for individual image labels
                    # XSegLite: per-sample loss for gradient text overlay
                    if hasattr(model, '_last_loss_per_sample') and model._last_loss_per_sample is not None:
                        v = model._last_loss_per_sample
                        payload['src_loss_vec'] = v.tolist() if hasattr(v, 'tolist') else list(v)
                    elif hasattr(model, '_last_src_loss_per_sample') and model._last_src_loss_per_sample is not None:
                        payload['src_loss_vec'] = model._last_src_loss_per_sample.tolist()
                    if hasattr(model, '_last_dst_loss_per_sample') and model._last_dst_loss_per_sample is not None:
                        payload['dst_loss_vec'] = model._last_dst_loss_per_sample.tolist()
                    pm = getattr(model, '_preview_masks', None)
                    if pm is not None:
                        payload['mask_data'] = pm
                    # 只在真的拿到图时才缓存。previews 为空说明训练还没跑满一轮
                    # （last_sample 还没生成），那种结果不能缓存 —— 否则后续
                    # 请求会一直命中『空』，界面永远停在『还没有预览图』。
                    if previews:
                        _pv_cache['iter'] = _cur_it
                        _pv_cache['payload'] = payload
                    c2s.put(payload)
                else:
                    previews = [( 'debug, press update for new', model.debug_one_iter())]
                    c2s.put ( {'op':'show', 'previews': previews} )
                e.set() #Set the GUI Thread as Ready

            def _push_settings_to_cache(model, webui):
                """Read current generator settings and push to WebUI cache."""
                try:
                    gl = model.get_training_data_generators()
                    if not gl or len(gl) < 2:
                        return
                    def _read_gen(g):
                        sp = g.sample_process_options
                        sp_data = {}
                        for k in ('random_flip', 'rotation_range', 'scale_range', 'tx_range', 'ty_range'):
                            if hasattr(sp, k):
                                v = getattr(sp, k)
                                if isinstance(v, np.ndarray):
                                    v = v.tolist()
                                sp_data[k] = v
                        ot_data = {}
                        for out in g.output_sample_types:
                            if isinstance(out, dict) and ('warp' in out or 'ct_mode' in out):
                                for k in ('warp', 'transform', 'ct_mode', 'random_hsv_shift_amount'):
                                    if k in out:
                                        v = out[k]
                                        if isinstance(v, np.floating):
                                            v = float(v)
                                        elif isinstance(v, np.integer):
                                            v = int(v)
                                        elif isinstance(v, np.ndarray):
                                            v = v.tolist()
                                        elif k == 'ct_mode' and v is None:
                                            v = 'none'
                                        ot_data[k] = v
                                break
                        # Fill missing keys with effective defaults (V2 generator behaviour)
                        for k, d in {'warp':False, 'transform':True, 'ct_mode':None,
                                     'random_hsv_shift_amount':0}.items():
                            ot_data.setdefault(k, d)
                        ld_data = {}
                        if hasattr(g, 'loader') and g.loader is not None:
                            bs = getattr(g.loader, 'batch_size', None)
                            if bs is not None:
                                ld_data['batch_size'] = int(bs)
                        return {
                            'sample_process_options': sp_data,
                            'output_sample_types': ot_data,
                            'loader': ld_data,
                        }
                    mo = {}
                    for k in ('crash_threshold', 'backup_interval', 'max_backups',
                              'resolution', 'face_type', 'archi', 'ae_dims', 'e_dims', 'd_dims', 'd_mask_dims',
                              'adabelief', 'clipgrad', 'gan_power', 'gan_patch_size', 'gan_dims',
                              'lr', 'lr_cos', 'lr_dropout', 'use_bf16', 'models_opt_on_gpu',
                              'random_warp', 'random_hsv_power',
                              'random_src_flip', 'random_dst_flip',
                              'eyes_mouth_prio', 'uniform_yaw', 'blur_out_mask', 'use_fast_generator',
                              'gradient_checkpointing', 'pretrain', 'true_face_power', 'face_style_power',
                              'bg_style_power', 'vgg_perceptual_power', 'fixed_d_feature_power', 'fixed_d_logit_power', 'masked_training', 'write_preview_history', 'target_iter'):
                        if k in model.options:
                            mo[k] = model.options[k]
                    mo['model_name'] = model.get_model_name()
                    mo['model_dir'] = str(model.get_model_root_path())
                    webui.update_cache({
                        'settings_src': _read_gen(gl[0]),
                        'settings_dst': _read_gen(gl[1]),
                        'model_options': mo,
                    })
                except Exception:
                    pass

            def _apply_settings_update(model, params):
                """Apply settings update to model generators."""
                try:
                    gl = model.get_training_data_generators()
                    if not gl or len(gl) < 2:
                        return
                    logs = []
                    logged = set()
                    def _apply_to_gen(g, updates, side_name):
                        sp = updates.get('sample_process_options', {})
                        if sp and hasattr(g, 'sample_process_options'):
                            spo = g.sample_process_options
                            for k, v in sp.items():
                                if hasattr(spo, k):
                                    old = getattr(spo, k)
                                    if old != v:
                                        setattr(spo, k, v)
                                        logs.append(f'[control] {side_name} SP.{k}: {old} -> {v}')
                        otypes = updates.get('output_sample_types', {})
                        if otypes:
                            key_order = ('warp', 'transform', 'ct_mode', 'random_hsv_shift_amount')
                            for out in g.output_sample_types:
                                if isinstance(out, dict):
                                    for k in key_order:
                                        if k in otypes:
                                            v = otypes[k]
                                            if k == 'ct_mode' and v == 'none':
                                                v = None
                                            old = out.get(k, {'warp':False, 'transform':True, 'ct_mode':None,
                                                               'random_hsv_shift_amount':0}.get(k))
                                            if old != v:
                                                out[k] = v
                                                lk = f'OT.{k}'
                                                if lk not in logged:
                                                    logged.add(lk)
                                                    logs.append(f'[control] OT.{k}: {old} -> {v}')
                        ld = updates.get('loader', {})
                        if ld and hasattr(g, 'loader') and g.loader is not None:
                            for k, v in ld.items():
                                if hasattr(g.loader, k):
                                    old = getattr(g.loader, k)
                                    if old != v:
                                        setattr(g.loader, k, v)
                                        lk = f'LD.{k}'
                                        if lk not in logged:
                                            logged.add(lk)
                                            logs.append(f'[control] LD.{k}: {old} -> {v}')
                    if 'src' in params:
                        _apply_to_gen(gl[0], params['src'], 'SRC')
                    if 'dst' in params:
                        _apply_to_gen(gl[1], params['dst'], 'DST')
                    for line in logs:
                        io.log_info(line)
                    # Clear loader buffers so fresh items reflect new settings
                    for g in gl:
                        try:
                            if hasattr(g, 'loader') and g.loader is not None:
                                g.loader.clear_cache()
                        except Exception:
                            pass
                except Exception:
                    pass

            # 能在训练中直接改、且真的会生效的参数。
            # 判断标准：只影响「这一批喂进去的图 / 这一批的损失权重」，不改网络形状、
            # 不改 batch、不动优化器状态。
            _HOT_KEYS = {
                # 保存 / 备份 / 崩溃判定
                'crash_threshold', 'backup_interval', 'max_backups',
                # 损失权重（每步现算）
                'face_style_power', 'bg_style_power',
                # 训练策略开关
                'masked_training', 'blur_out_mask', 'eyes_mouth_prio', 'uniform_yaw',
                # 学习率 + 调度：优化器每步读这些属性（lr_cos / lr_total_steps /
                # lr_warmup_steps / _lr_factor / _lr_patience / _lr_min_ratio）
                'lr', 'lr_cos', 'lr_total_steps', 'lr_warmup_steps',
                'lr_plateau_factor', 'lr_plateau_patience', 'lr_plateau_min_ratio',
                # 数据增强（改的是生成器里每个样本项的配置）
                'random_src_flip', 'random_dst_flip', 'random_hsv_power',
                'random_warp', 'random_occlusion', 'random_noise',
                'random_color_power', 'random_color_alg',
                # 颜色迁移模式（影响输入项与目标项的 ct_mode）
                'ct_mode',
                # 刚性形变（旋转 / 缩放 / 平移范围）—— 改生成器的 sample_process_options
                'rotation_range', 'scale_range', 't_range',
                # 眼睛 / 嘴巴缩放、边缘增强 —— 每步现读的属性
                'eyes_scale', 'mouth_scale', 'edge_enhance_power',
                # 身份损失：_id_power() 每步读 self.options
                'id_loss_power',
                # 固定判别器（权重常驻、模块惰性加载）：每步读 self.options
                'fixed_d_feature_power', 'fixed_d_logit_power',
                # 每步读 options 的开关 / 调度
                'nan_guard',            # _opt_step_with_nan_guard / PrecisionKeeper 每步读
                'preview_grade_alg',    # 预览时读
                'target_iter',          # 主循环每步查 model.target_iter
                'accum_steps',          # 每步读 options（梯度累积）
                'gradient_checkpointing',  # train_one_step 里每步读（只改执行路径，数学等价）
                'clipgrad',             # 优化器属性 clipnorm（每步读）→ 热改全部优化器
                'write_train_log',      # _write_train_log_row 每行读 options
                'write_preview_history',  # 保存预览时读 model 属性
                'vgg_perceptual_power', # 每步读 model.vgg_perceptual_power；从 0 开启会懒建 extractor
                'gan_power',            # 每步读 model.gan_power（判别器已存在时才能热改）
                'true_face_power',      # 每步读 options（code_discriminator 已存在时才能热改）
                # Inter code 分布日志：train_one_iter 里每步读 options
                'log_code_stats',
            }
            def _apply_model_options(model, updates):
                for k, v in updates.items():
                    if k not in _HOT_KEYS:
                        io.log_info(f'[control] 跳过不可热更新参数: {k}')
                        continue
                    try:
                        old = model.options.get(k)
                        if old == v:
                            continue

                        # 学习率——先校验再保存
                        if k == 'lr':
                            try:
                                v = float(v)
                            except (ValueError, TypeError):
                                io.log_info(f'[control] 忽略无效学习率: {v!r}')
                                continue
                            model.options[k] = v
                            io.log_info(f'[control] Model option {k}: {old} -> {v}')
                            # ★ 只改 opt.lr 不够：优化器实际用的是 lr_cur（0 维 Parameter，
                            #   平台期衰减 / 存档都走它），get_lr() 也读 lr_cur →
                            #   不改 lr_cur 的话日志/更新都还是旧 lr（热改“成功”但没生效）。
                            #   主优化器 + 辅助优化器都同步，并清掉平台期基准。
                            for _on in ('src_dst_opt', 'D_code_opt', 'D_src_dst_opt'):
                                _o = getattr(model, _on, None)
                                if _o is None:
                                    continue
                                # 判别器不跟主模型一起放大 lr（封顶 3e-4）：否则 D 迅速变强
                                # → GAN 项压过重建 → 残差爆掉
                                _v = v if _on == 'src_dst_opt' else min(float(v), 3e-4)
                                try:
                                    _o.lr = _v
                                except Exception:
                                    pass
                                try:
                                    _lc = getattr(_o, 'lr_cur', None)
                                    if _lc is not None and hasattr(_lc, 'fill_'):
                                        import torch as _torch
                                        with _torch.no_grad():
                                            _lc.fill_(_v)
                                except Exception:
                                    pass
                                try:
                                    _o._lr_best_base = None
                                    _o._loss_hist = []
                                except Exception:
                                    pass
                        else:
                            # 空值不要写进 options：写过之后 `.get(k, 默认)` 返回 None，
                            # 后面任何 int()/float() 都会炸。backup_interval 就吃过这个亏 ——
                            # 训练跑几分钟后突然因 TypeError 保存退出，界面只显示「已停止」。
                            # 只有 ct_mode 允许 None（= none 模式），单独放行。
                            if v is None and k != 'ct_mode':
                                io.log_info(f'[control] 忽略空值参数 {k}（保持 {old!r}）')
                                continue
                            model.options[k] = v
                            io.log_info(f'[control] Model option {k}: {old} -> {v}')

                        # LR 调度：改的是优化器对象上的属性（每步读），主优化器 + 可选的两个
                        # 辅助优化器（code_discriminator / GAN）一起改。
                        if k in ('lr_cos', 'lr_total_steps', 'lr_warmup_steps',
                                 'lr_plateau_factor', 'lr_plateau_patience',
                                 'lr_plateau_min_ratio'):
                            _nopt = 0
                            for _on in ('src_dst_opt', 'D_code_opt', 'D_src_dst_opt'):
                                _o = getattr(model, _on, None)
                                if _o is None:
                                    continue
                                try:
                                    if k == 'lr_cos':
                                        _o.lr_cos = int(v)
                                    elif k == 'lr_total_steps':
                                        _o.lr_total_steps = int(v)
                                    elif k == 'lr_warmup_steps':
                                        _o.lr_warmup_steps = int(v)
                                    elif k == 'lr_plateau_factor':
                                        _o._lr_factor = float(v)
                                    elif k == 'lr_plateau_patience':
                                        _o._lr_patience = int(v) or (int(getattr(_o, 'lr_cos', 0) or 0) or 2000)
                                    else:
                                        _o._lr_min_ratio = float(v)
                                    _nopt += 1
                                except Exception:
                                    pass
                            io.log_info(f'[control] LR 调度 {k} -> {v}（已更新 {_nopt} 个优化器）')
                        elif k == 'nan_guard':
                            try:
                                if getattr(model, '_prec', None) is not None:
                                    model._prec.nan_guard = bool(v)
                            except Exception:
                                pass
                        elif k == 'clipgrad':
                            _nopt = 0
                            for _on in ('src_dst_opt', 'D_code_opt', 'D_src_dst_opt'):
                                _o = getattr(model, _on, None)
                                if _o is None:
                                    continue
                                try:
                                    _o.clipnorm = 1.0 if bool(v) else 0.0
                                    _nopt += 1
                                except Exception:
                                    pass
                            io.log_info(f'[control] clipgrad -> {bool(v)}（已更新 {_nopt} 个优化器 clipnorm）')
                        elif k == 'gan_power':
                            try:
                                _gp = float(v)
                            except (TypeError, ValueError):
                                _gp = 0.0
                            if _gp != 0.0 and getattr(model, 'D_src', None) is None:
                                model.options[k] = old
                                io.log_info('[control] gan_power 从 0 打开需要重启训练（模型里没有判别器 D_src），本次忽略')
                            else:
                                model.gan_power = _gp
                                io.log_info(f'[control] gan_power -> {_gp}')
                        elif k == 'true_face_power':
                            try:
                                _tfp = float(v)
                            except (TypeError, ValueError):
                                _tfp = 0.0
                            if _tfp != 0.0 and getattr(model, 'code_discriminator', None) is None:
                                model.options[k] = old
                                io.log_info('[control] true_face_power 从 0 打开需要重启训练（模型里没有 code_discriminator），本次忽略')
                            else:
                                model.options[k] = _tfp
                        elif k == 'vgg_perceptual_power':
                            try:
                                _vp = float(v)
                            except (TypeError, ValueError):
                                _vp = 0.0
                            if _vp > 0.0 and getattr(model, 'vgg_extractor', None) is None:
                                try:
                                    _mmod = sys.modules.get(type(model).__module__)
                                    _VGG = getattr(_mmod, 'VGGFeatureExtractor', None)
                                    if _VGG is None:
                                        raise RuntimeError('找不到 VGGFeatureExtractor')
                                    model.vgg_extractor = _VGG().to(model.device)
                                except Exception as _vge:
                                    _vp = 0.0
                                    model.options[k] = 0.0
                                    io.log_info(f'[control] vgg_perceptual_power 启用失败（{type(_vge).__name__}: {str(_vge)[:120]}），保持 0')
                            model.vgg_perceptual_power = _vp
                            io.log_info(f'[control] vgg_perceptual_power -> {_vp}')
                        elif k == 'max_backups':
                            model.max_backups = int(v)
                        # 数据增强 / 颜色迁移：直接改生成器里每个样本项的配置。
                        # 默认只改 output_sample_types[0]（每路生成器的第一项就是「喂进网络的输入图」），
                        # 目标项该不该一起改由模型自己决定，我们不动它 ——
                        # 例外：ct_mode（输入/目标要一致）、random_hsv_power（HSV 色调
                        # 同时作用于输入+重建目标，重建目标 = 变色后的原图）。
                        elif k in ('random_warp', 'random_occlusion', 'random_noise',
                                   'random_color_power', 'random_hsv_power', 'ct_mode'):
                            _FIELD = {
                                'random_warp': 'warp',
                                'random_occlusion': 'random_occlusion',
                                'random_noise': 'random_noise',
                                'random_color_power': 'random_color_cast',
                                'random_hsv_power': 'random_hsv_shift_amount',
                                'ct_mode': 'ct_mode',
                            }[k]
                            try:
                                _val = v
                                if k in ('random_warp', 'random_occlusion', 'random_noise'):
                                    _val = bool(v)
                                elif k == 'random_color_power':
                                    _alg = str(model.options.get('random_color_alg', 'none') or 'none').lower()
                                    _val = 0.0 if _alg == 'none' else float(v)
                                elif k == 'random_hsv_power':
                                    _val = float(v)
                                elif k == 'ct_mode':
                                    _val = None if str(v) in ('', 'none', 'None') else str(v)

                                _n = 0
                                # SampleProcessor.SampleType.FACE_IMAGE（Trainer 不 import samplelib，
                                # 这里直接用数值：输入项 / 目标项 / 偏色原图项都是它，遮罩项=3）
                                _SPST_FACE_IMAGE = 2
                                for _gen in model.get_training_data_generators():
                                    _ots = getattr(_gen, 'output_sample_types', None) or []
                                    for _i, _item in enumerate(_ots):
                                        if not isinstance(_item, dict):
                                            continue
                                        if k == 'random_hsv_power':
                                            # 随机 HSV 是「整张样本」的色调扰动：输入项 + 重建目标项
                                            # （+ 偏色原图项）都要用同一幅度（同 seed → 同一色调）。
                                            # 以前这里只改 _i == 0（输入项）→ 热调后输入变色、
                                            # 目标还是旧值(0)，pred 不变色；现在 FACE_IMAGE 项全改。
                                            if _item.get('sample_type') != _SPST_FACE_IMAGE:
                                                continue
                                            if _item.get('preview_only'):
                                                continue      # 预览用干净原图：永远不带 HSV
                                            _item[_FIELD] = _val
                                            _n += 1
                                            continue
                                        if _FIELD not in _item:
                                            continue
                                        if k != 'ct_mode' and _i != 0:
                                            continue
                                        _item[_FIELD] = _val
                                        _n += 1
                                    # 缓存里可能存着按旧参数生成好的样本，清掉
                                    try:
                                        if getattr(_gen, 'loader', None) is not None:
                                            _gen.loader.clear_cache()
                                    except Exception:
                                        pass

                                if k == 'random_color_power':
                                    model.random_color_power = float(_val)
                                elif k == 'random_color_alg':
                                    model.random_color_alg = str(v)
                                io.log_info(f'[control] {k} -> {_val}（已更新 {_n} 个样本项）')
                            except Exception as _we:
                                io.log_info(f'[control] {k} 热更新失败: {_we}')
                        # 刚性形变范围：生成器里存的是 [-v, v] 区间，
                        # 参数页填的是单边幅值（旋转 20 度 / 缩放 0.15 / 平移 0.05）
                        elif k in ('rotation_range', 'scale_range', 't_range'):
                            try:
                                _amp = abs(float(v))
                                _ATTRS = {'rotation_range': ('rotation_range',),
                                          'scale_range': ('scale_range',),
                                          't_range': ('tx_range', 'ty_range')}[k]
                                _n = 0
                                _gl = model.get_training_data_generators()
                                if _gl:
                                    for _gen in _gl:
                                        _spo = getattr(_gen, 'sample_process_options', None)
                                        if _spo is None:
                                            continue
                                        for _a in _ATTRS:
                                            if hasattr(_spo, _a):
                                                setattr(_spo, _a, [-_amp, _amp])
                                                _n += 1
                                        try:
                                            if getattr(_gen, 'loader', None) is not None:
                                                _gen.loader.clear_cache()
                                        except Exception:
                                            pass
                                io.log_info(f'[control] {k} -> ±{_amp}（已更新 {_n} 处）')
                            except Exception as _we:
                                io.log_info(f'[control] {k} 热更新失败: {_we}')

                        # 均匀偏航：采样开关在 loader 上，只改 model 属性不生效
                        elif k == 'uniform_yaw':
                            try:
                                _uv = bool(v)
                                model.uniform_yaw = _uv
                                _n = 0
                                for _gen in model.get_training_data_generators():
                                    _ld = getattr(_gen, 'loader', None)
                                    if _ld is not None and hasattr(_ld, 'use_yaw_sampling'):
                                        _ld.use_yaw_sampling = _uv
                                        _n += 1
                                io.log_info(f'[control] uniform_yaw -> {_uv}（已更新 {_n} 个 loader）')
                            except Exception as _we:
                                io.log_info(f'[control] uniform_yaw 热更新失败: {_we}')

                        # 翻转——更新对应生成器的 sample_process_options
                        elif k in ('random_src_flip', 'random_dst_flip'):
                            try:
                                gl = model.get_training_data_generators()
                                if gl:
                                    idx = 0 if k == 'random_src_flip' else 1
                                    if idx < len(gl) and hasattr(gl[idx], 'sample_process_options'):
                                        gl[idx].sample_process_options.random_flip = bool(v)
                            except Exception:
                                pass
                        elif hasattr(model, k):
                            setattr(model, k, bool(v) if isinstance(v, bool) else type(old)(v) if old is not None else v)
                    except Exception as e:
                        io.log_info(f'[control] 更新参数 {k} 失败: {e}')

            # Push initial generator settings to WebUI cache
            if _webui_trainer is not None:
                try:
                    _push_settings_to_cache(model, _webui_trainer)
                except Exception:
                    pass

            if model.get_target_iter() != 0:
                if is_reached_goal:
                    io.log_info('模型已训练到目标迭代次数，可以使用预览。')
                    # ★ 启动时就已经达标（iter >= target_iter）。
                    #   以前这里只打一行日志就往下走，而主力训练循环里的 break
                    #   在 `if not is_reached_goal:` **块内部** —— 整块被跳过，
                    #   break 永远执行不到，于是主循环空转、进程永不退出。
                    #   一条命令跑两次就能复现：第一次正常训完退出，第二次启动
                    #   直接卡死。
                    io.log_info('[退出] 启动时已达标，直接收工')
                    # ★ 必须先 e.set()。主线程 main() 卡在 e.wait() 等「模型加载完」，
                    #   而这个 Event 只有在 send_preview() 里才会被 set —— 已达标的
                    #   模型根本不进训练循环，永远走不到那里，主线程就永久阻塞。
                    #   这是「第二次启动卡死」的真正原因（训练线程已经 return 了，
                    #   日志也打完了，进程却还在）。
                    try:
                        e.set()
                    except Exception:
                        pass
                    try:
                        _lock_cleanup()
                    except Exception:
                        pass
                    c2s.put({'op': 'close'})
                    io.log_info('[退出] 已发出 close，线程返回')
                    return
                else:
                    io.log_info('开始训练。目标迭代次数：%d。按“回车（Enter）”停止训练并保存模型。' % ( model.get_target_iter()  ) )
            else:
                io.log_info('开始训练。按“回车（Enter）”停止训练并保存模型。')

            last_backup_iter = model.get_iter()
            model.max_backups = _opt_int(model, 'max_backups', 3)
            backup_interval = _opt_int(model, 'backup_interval', 1000)

            # execute_programs is optional; normalize to a safe iterable.
            if execute_programs is None:
                execute_programs = []
            elif not isinstance(execute_programs, (list, tuple)):
                execute_programs = []

            _normalized_execute_programs = []
            for x in execute_programs:
                try:
                    prog_time, prog = x[0], x[1]
                except Exception:
                    continue
                _normalized_execute_programs.append([prog_time, prog, time.time()])
            execute_programs = _normalized_execute_programs

            for i in itertools.count(0,1):
                if not debug:
                    cur_time = time.time()

                    for x in execute_programs:
                        prog_time, prog, last_time = x
                        exec_prog = False
                        if prog_time > 0 and (cur_time - start_time) >= prog_time:
                            x[0] = 0
                            exec_prog = True
                        elif prog_time < 0 and (cur_time - last_time)  >= -prog_time:
                            x[2] = cur_time
                            exec_prog = True

                        if exec_prog:
                            try:
                                exec(prog)
                            except Exception as e:
                                print("无法执行程序片段: %s" % (prog) )

                    if not is_reached_goal:

                        if model.get_iter() == 0:
                            io.log_info("")
                            io.log_info("正在尝试进行首次迭代。如果出现错误，请降低模型参数/配置。")
                            io.log_info("")
                            
                            if sys.platform[0:3] == 'win':
                                io.log_info("!!!")
                                io.log_info("Windows 10 用户重要提示：为保证正常运行，请按下图进行设置。")
                                io.log_info("https://i.imgur.com/B7cmDCB.jpg")
                                io.log_info("!!!")

                        iter, iter_time = model.train_one_iter()

                        # Push real-time iter/loss to WebUI (every iteration)
                        if _webui_trainer is not None:
                            try:
                                _webui_trainer.update_cache({
                                    'iter': iter,
                                    'loss_history': model.get_loss_history(),
                                })
                            except Exception:
                                pass

                        # Check for pending settings update from WebUI
                        try:
                            settings_update = _webui_trainer.get_settings_update()
                            if settings_update is not None:
                                _apply_settings_update(model, settings_update)
                                _push_settings_to_cache(model, _webui_trainer)
                        except Exception:
                            pass

                        # Check for pending model option updates from WebUI
                        try:
                            model_updates = _webui_trainer.get_model_options_update()
                            if model_updates is not None:
                                _apply_model_options(model, model_updates)
                                _push_settings_to_cache(model, _webui_trainer)
                        except Exception:
                            pass

                        if (not is_reached_goal) and (not debug) and max_iters > 0 and (iter - start_iter) >= max_iters:
                            io.log_info(f'\n已达到 max_iters={max_iters}。正在保存并停止。')
                            model_save()
                            is_reached_goal = True
                            send_preview()
                            i = -1
                            break

                        loss_history = model.get_loss_history()
                        time_str = time.strftime("[%H:%M:%S]")

                        # 当前实际学习率。调度器（余弦退火 / 平台期衰减）会让它随时变化，
                        # 只看起始 lr 没法判断"现在是多少"，所以直接打进日志。
                        # 格式 "lr:1.23e-05"；拿不到就显示 "lr:?"，不影响训练。
                        _opt = getattr(model, 'src_dst_opt', None)
                        try:
                            if _opt is not None and hasattr(_opt, 'get_lr'):
                                _lr_now = float(_opt.get_lr())
                                lr_txt = "[lr:{0:.2e}]".format(_lr_now)
                            else:
                                lr_txt = "[lr:?]"
                        except Exception:
                            lr_txt = "[lr:?]"

                        if iter_time >= 10:
                            loss_string = "{0}[#{1:06d}][{2:.5s}s]{3}".format ( time_str, iter, '{:0.4f}'.format(iter_time), lr_txt )
                        else:
                            loss_string = "{0}[#{1:06d}][{2:04d}ms]{3}".format ( time_str, iter, int(iter_time*1000), lr_txt )

                        if shared_state['after_save']:
                            shared_state['after_save'] = False

                            # ★ 不能用 loss_history[save_iter:iter]：
                            #   save_iter / iter 是**迭代数**（可到几百万），而 loss_history
                            #   是列表。loss_history 有 5 万条上限（见 ModelBase 的
                            #   _LOSS_HISTORY_CAP），跑到几十万步之后长度早就跟不上迭代数，
                            #   这个切片必然是空的 —— np.mean([]) 返回标量 nan，
                            #   `for loss_value in nan` 抛 TypeError，训练在**每次备份之后**
                            #   立刻异常退出并保存。实测 405.8 万步时必崩。
                            #   改成按「最后 N 条」取，N 就是这次保存间隔的步数。
                            _win = max(1, iter - save_iter)
                            _rows = loss_history[-_win:] if loss_history else []
                            if _rows:
                                _mean = np.mean(_rows, axis=0)
                                # 单列 loss 时 np.mean 会退化成标量，迭代会抛 TypeError
                                try:
                                    _vals = list(_mean)
                                except TypeError:
                                    _vals = [float(_mean)]
                                loss_string += _loss_row_text(model, _vals)

                            io.log_info (loss_string)

                            save_iter = iter
                        elif loss_history:
                            loss_string += _loss_row_text(model, loss_history[-1])

                            if io.is_colab():
                                io.log_info ('\r' + loss_string, end='')
                            else:
                                io.log_info (loss_string, end='\r')
                        else:
                            # loss_history 空（刚裁完 / 刚加载完还没记第一条）：只打时间戳那部分
                            io.log_info (loss_string, end='\r')

                        if model.get_iter() == 1:
                            model_save()

                        if model.get_target_iter() != 0 and model.is_reached_iter_goal():
                            io.log_info ('已达到目标迭代次数。')
                            model_save()
                            is_reached_goal = True
                            io.log_info ('现在可以使用预览。')
                            # ★ 达到目标就收工。以前这里只设标志不退出，于是：
                            #     训练线程卡在下面 `while not s2c.empty()` 等 close；
                            #     主线程卡在 s2c.empty() 等 trainerThread 发 close；
                            #   两个线程互相等 —— 表现就是「保存完了、预览也写了，
                            #   进程永远不退出」，还一直占着 GPU 显存和模型锁。
                            #
                            #   没有「保持线程活着好让用户看预览」这种需求：
                            #   训练结束后本来就该退出，想看预览重新启动就是了。
                            #   挂着进程才是问题 —— 显存、模型锁、端口全被占着。
                            break
                
                # 迭代间隔备份 (0 = 禁用自动备份)
                _bi = _opt_int(model, 'backup_interval', 1000)
                if not is_reached_goal and _bi > 0 and (model.get_iter() - last_backup_iter) >= _bi:
                    last_backup_iter = model.get_iter()
                    model_save()
                    model_backup()
                    send_preview()

                if i==0:
                    send_preview()

                if debug:
                    time.sleep(0.005)

                while not s2c.empty():
                    input = s2c.get()
                    op = input['op']
                    if op == 'save':
                        model_save()
                    elif op == 'backup':
                        model_backup()
                    elif op == 'preview':
                        if is_reached_goal:
                            model.pass_one_iter()
                        send_preview()
                    elif op == 'close':
                        model_save()
                        # 保存是显式落盘的（每个 .pth / .dat 都 close 过），之后再做的
                        # finalize()（关两个 SampleLoader 的 worker）对进程退出没有任何
                        # 意义 —— 实测那段要 10 秒以上，用户感知就是「模型明明存完了，
                        # 界面还卡在正在停止」。直接 _exit，让操作系统回收显存 / 内存 /
                        # 子进程，也跳过 atexit 和各种 __del__ 的排队。
                        try:
                            import os as _os
                            _os._exit(0)
                        except Exception:
                            pass
                        i = -1
                        break

                if i == -1:
                    break



            model.finalize()

        except Exception as e:
            print ('Error: %s' % (str(e)))
            traceback.print_exc()
            # ★ 崩了也要先把当前进度存下来。以前这里只有 print + traceback，然后
            #   break —— OOM / 坏样本 / 任何异常都会让「上一次备份之后的所有迭代」
            #   白跑（用户感知：跑了三小时，进度退回两小时前）。
            #   保存本身失败也无所谓（大概率是同一个 OOM），但不能不试。
            _is_oom = ("out of memory" in str(e).lower()
                       or type(e).__name__ in ("OutOfMemoryError", "CudaError"))
            if _is_oom:
                io.log_info("[!] 显存不够（OOM）。先把当前进度存一份，再退出 —— "
                            "下次启动会从这里续跑。想继续跑就调小 batch_size。")
                try:
                    import torch as _torch
                    _torch.cuda.empty_cache()
                except Exception:                                  # noqa: BLE001
                    pass
            else:
                io.log_info("[!] 训练异常终止。先把当前进度存一份，再退出。")
            try:
                model.save()
                io.log_info("[+] 已保存到 iter %d" % int(getattr(model, 'iter', 0) or 0))
            except Exception as _se:                           # noqa: BLE001
                io.log_info("[!] 保存也没成功（%s）—— 磁盘上还是上一次备份" % str(_se)[:120])
        break
    # 清理进程锁
    try:
        _lock_cleanup()
    except Exception:
        pass
    c2s.put ( {'op':'close'} )



def main(**kwargs):
    io.log_info ("正在运行训练器。\r\n")

    no_preview = kwargs.get('no_preview', False)

    s2c = queue.Queue()
    c2s = queue.Queue()

    e = threading.Event()
    model_ready_event = threading.Event()
    kwargs['model_ready_event'] = model_ready_event
    # daemon=True：主线程收工后不陪这个训练线程。
    # 它是非 daemon 的时候，只要训练线程卡住（等输入、等锁、等 GPU），
    # 进程就永远退不出 —— 用户只能去任务管理器杀。
    thread = threading.Thread(target=trainerThread, args=(s2c, c2s, e),
                              kwargs=kwargs, daemon=True)
    thread.start()

    # 不再等模型加载：控制口立刻起，加载期间也能响应 /request-quit（以前这里会卡住整个主循环）
    _webui = None
    try:
        import train_control as _webui_module
        _webui_module.start_webui_server(
            port=int(kwargs.get('webui_port', 6790)),
            model_dir=str(kwargs.get('saved_models_path', '.')),
            password=kwargs.get('webui_password'),
        )
        _webui = _webui_module
    except Exception as exc:
        print(f'[control] 启动失败: {exc}')

    # 4.1 不再自动打开浏览器：那个 4.0 WebUI 入口已经移除。

    e.wait() #Wait for inital load to occur.

    if no_preview:
        _preview_pending = False
        while True:
            if not c2s.empty():
                input = c2s.get()
                op = input.get('op','')
                if op == 'close':
                    break
                if op == 'show' and _webui is not None:
                    _webui.update_cache({
                        'iter': input.get('iter', 0),
                        'loss_history': input.get('loss_history', []),
                    })
                    # Encode and cache previews when requested
                    if _preview_pending:
                        previews = input.get('previews')
                        if previews:
                            try:
                                encoded = {}
                                for name, bgr in previews:
                                    img = (np.clip(bgr, 0, 1) * 255).astype(np.uint8)
                                    ok, jpg = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 100])
                                    if ok:
                                        encoded[name] = jpg.tobytes()
                                # Pass filename labels and losses alongside previews
                                labels = {
                                    'src_fnames': input.get('src_filenames', []),
                                    'dst_fnames': input.get('dst_filenames', []),
                                    'n_samples': input.get('n_samples', 0),
                                    'n_cols': input.get('n_cols', 5),
                                    'col_spec': input.get('col_spec', None),
                                    'grade_name': input.get('grade_name', None),
                                    'src_loss': input.get('src_loss', 0),
                                    'dst_loss': input.get('dst_loss', 0),
                                    'src_loss_vec': input.get('src_loss_vec', []),
                                    'dst_loss_vec': input.get('dst_loss_vec', []),
                                }
                                _webui.update_cache({'previews': encoded, 'preview_labels': labels})
                            finally:
                                _preview_pending = False

            # WebUI 远程控制事件
            if _webui is not None:
                if _webui.is_preview_requested():
                    _webui.clear_preview_request()
                    _preview_pending = True
                    s2c.put({'op': 'preview'})
                if _webui.is_close_requested():
                    io.log_info('收到WebUI退出请求，正在保存并退出…')
                    _webui.clear_close_request()
                    _webui.clear_save_request()  # close already saves, avoid redundant save op
                    s2c.put({'op': 'close'})
                elif _webui.is_save_requested():
                    s2c.put({'op': 'save'})
                    _webui.clear_save_request()

            try:
                io.process_messages(0.1)
            except KeyboardInterrupt:
                s2c.put ( {'op': 'close'} )
    else:
        wnd_name = "Training preview"
        io.named_window(wnd_name)
        io.capture_keys(wnd_name)

        # Some OpenCV builds / Windows desktop setups may intermittently report a newly created
        # window as not visible, which would instantly trigger a clean shutdown.
        # Provide a debounce and an escape hatch via env vars.
        # 默认禁用自动关闭（OpenCV 窗口在无 GUI 环境下不可见时仍可正常训练）
        # 设置 DFL_ENABLE_TRAIN_PREVIEW_AUTOCLOSE=1 以恢复旧行为
        disable_preview_autoclose = str(os.environ.get('DFL_ENABLE_TRAIN_PREVIEW_AUTOCLOSE', '')).strip().lower() not in (
            '1', 'y', 'yes', 'true', 'on'
        )
        try:
            preview_autoclose_grace_sec = float(os.environ.get('DFL_TRAIN_PREVIEW_AUTOCLOSE_GRACE_SEC', '2.0'))
        except Exception:
            preview_autoclose_grace_sec = 2.0
        preview_loop_start_time = time.time()
        invisible_consecutive = 0

        previews = None
        loss_history = None
        selected_preview = 0
        update_preview = False
        is_showing = False
        is_waiting_preview = False
        show_last_history_iters_count = 10000
        iter = 0
        close_requested = False
        close_requested_time = 0.0
        selected_preview_name = ''

        # 缓存：基础图（无文字）、loss图、文件名、loss值
        cached_base = None
        cached_loss_img = None
        cached_loss_iter = -1
        cached_src_fnames = []
        cached_dst_fnames = []
        cached_src_loss = ''
        cached_dst_loss = ''
        cached_src_loss_val = 0.0
        cached_dst_loss_val = 0.0
        cached_src_loss_vec = []
        cached_dst_loss_vec = []
        cached_n_samples = 0
        cached_n_cols = 0
        cached_col_spec = None
        cached_grade_name = None
        cached_mask_data = None
        _webui_cached_previews = None
        _webui_preview_pending = False
        while True:
            # If user closed the window via OS controls, request a clean shutdown.
            if (not close_requested) and (not disable_preview_autoclose) and is_showing:
                try:
                    # OpenCV returns < 1 when window is closed/hidden.
                    if (time.time() - preview_loop_start_time) >= preview_autoclose_grace_sec:
                        if cv2.getWindowProperty(wnd_name, cv2.WND_PROP_VISIBLE) < 1:
                            invisible_consecutive += 1
                        else:
                            invisible_consecutive = 0

                        # Debounce: require a few consecutive reads to avoid false positives.
                        if invisible_consecutive >= 3:
                            io.log_info(
                                '检测到训练预览窗口已关闭/不可见，正在保存并退出… '
                                '(设置 DFL_ENABLE_TRAIN_PREVIEW_AUTOCLOSE=1 启用窗口检测自动退出)'
                            )
                            close_requested = True
                            close_requested_time = time.time()
                            s2c.put({'op': 'close'})
                except Exception:
                    pass

            if not c2s.empty():
                input = c2s.get()
                op = input['op']
                if op == 'show':
                    is_waiting_preview = False
                    loss_history = input['loss_history'] if 'loss_history' in input.keys() else None
                    previews = input['previews'] if 'previews' in input.keys() else None
                    iter = input['iter'] if 'iter' in input.keys() else 0
                    cached_src_fnames = input.get('src_filenames', [])
                    cached_dst_fnames = input.get('dst_filenames', [])
                    cached_src_loss_val = float(input['src_loss']) if 'src_loss' in input else 0.0
                    cached_dst_loss_val = float(input['dst_loss']) if 'dst_loss' in input else 0.0
                    cached_src_loss = f"{cached_src_loss_val:.4f}" if 'src_loss' in input else ''
                    cached_dst_loss = f"{cached_dst_loss_val:.4f}" if 'dst_loss' in input else ''
                    cached_src_loss_vec = input.get('src_loss_vec', [])
                    cached_dst_loss_vec = input.get('dst_loss_vec', [])
                    cached_n_cols = input.get('n_cols', 0)
                    cached_col_spec = input.get('col_spec', None)
                    cached_grade_name = input.get('grade_name', None)
                    cached_mask_data = input.get('mask_data')
                    cached_n_samples = input.get('n_samples', 0)

                    # Update WebUI and cache previews for on-demand encoding
                    if _webui is not None:
                        _webui.update_cache({
                            'iter': iter,
                            'loss_history': loss_history,
                        })
                        _webui_cached_previews = previews

                        # If WebUI requested a preview refresh, encode and push now
                        if _webui_preview_pending:
                            try:
                                encoded = {}
                                for name, bgr in previews:
                                    img = (np.clip(bgr, 0, 1) * 255).astype(np.uint8)
                                    ok, jpg = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 100])
                                    if ok:
                                        encoded[name] = jpg.tobytes()
                                labels = {
                                    'src_fnames': cached_src_fnames,
                                    'dst_fnames': cached_dst_fnames,
                                    'n_samples': cached_n_samples,
                                    'n_cols': cached_n_cols if cached_n_cols else 5,
                                    'col_spec': cached_col_spec,
                                    'grade_name': cached_grade_name,
                                    'src_loss': cached_src_loss_val,
                                    'dst_loss': cached_dst_loss_val,
                                    'src_loss_vec': cached_src_loss_vec,
                                    'dst_loss_vec': cached_dst_loss_vec,
                                }
                                _webui.update_cache({'previews': encoded, 'preview_labels': labels})
                            finally:
                                _webui_preview_pending = False

                    if previews is not None:
                        max_w = 0
                        max_h = 0
                        for (preview_name, preview_rgb) in previews:
                            (h, w, c) = preview_rgb.shape
                            max_h = max (max_h, h)
                            max_w = max (max_w, w)

                        max_size = 800
                        if max_h > max_size:
                            max_w = int( max_w / (max_h / max_size) )
                            max_h = max_size

                        #make all previews size equal
                        for preview in previews[:]:
                            (preview_name, preview_rgb) = preview
                            (h, w, c) = preview_rgb.shape
                            if h != max_h or w != max_w:
                                previews.remove(preview)
                                previews.append ( (preview_name, cv2.resize(preview_rgb, (max_w, max_h))) )
                        selected_preview = selected_preview % len(previews)
                        update_preview = True
                elif op == 'close':
                    break

            if update_preview:
                update_preview = False

                selected_preview_name = previews[selected_preview][0]
                selected_preview_rgb = previews[selected_preview][1]
                (h,w,c) = selected_preview_rgb.shape

                # GUI: 最多显示4行，WebUI不受限制
                _cell_w = w // 5
                _total_n = h // _cell_w
                if _total_n > 4:
                    selected_preview_rgb = selected_preview_rgb[:4 * _cell_w]

                # HEAD
                if close_requested:
                    elapsed = max(0.0, time.time() - close_requested_time)
                    head_lines = [
                        f'正在保存并退出…请稍候（{elapsed:0.1f}s）',
                        '[Ctrl+C]：强制退出',
                        ' ',
                    ]
                else:
                    head_lines = [
                        '[s]：保存  [b]：备份  [回车]：退出',
                        '[p]：刷新  [空格]：下一个预览  [l]：切换历史范围',
                        '预览："%s" [%d/%d]' % (selected_preview_name,selected_preview+1, len(previews) )
                        ]
                head_line_height = 15
                head_height = len(head_lines) * head_line_height
                head = np.ones ( (head_height,w,c) ) * 0.1

                for i in range(0, len(head_lines)):
                    t = i*head_line_height
                    b = (i+1)*head_line_height
                    head[t:b, 0:w] += imagelib.get_text_image (  (head_line_height,w,c) , head_lines[i], color=[0.8]*c )

                # 组装基础图（head + loss + 预览，不含文字覆盖）
                base = head
                if loss_history is not None:
                    if show_last_history_iters_count == 0:
                        loss_history_to_show = loss_history
                    else:
                        loss_history_to_show = loss_history[-show_last_history_iters_count:]
                    cached_loss_img = models.ModelBase.get_loss_history_preview(loss_history_to_show, iter, w, c)
                    base = np.concatenate([base, cached_loss_img], axis=0)
                base = np.concatenate([base, selected_preview_rgb], axis=0)
                cached_base = np.clip(base, 0, 1)

                # 记录样本数用于文字定位（来自 payload 或几何推算）
                if cached_n_samples == 0:
                    cached_n_samples = selected_preview_rgb.shape[0] // (selected_preview_rgb.shape[1] // 5)

            # 每帧：在缓存图上叠加动态文字
            if cached_base is not None:
                final = cached_base.copy()

                # 预览区域在组装图中的起始行（head固定45px，loss 100px）
                prev_start = 45 + (cached_loss_img.shape[0] if cached_loss_img is not None else 0)
                if prev_start >= final.shape[0]:
                    prev_start = 0

                # 在预览区域叠加文字
                if prev_start > 0 and cached_n_samples > 0:
                    preview_region = final[prev_start:, :, :]
                    ph, pw = preview_region.shape[:2]
                    n_cols = cached_n_cols if cached_n_cols else 5
                    cell_w = pw // n_cols
                    # rows = ph / cell_w (square cells), clamped to known sample count
                    actual_rows = ph // cell_w
                    n_rows = min(cached_n_samples, actual_rows) if actual_rows > 0 else cached_n_samples
                    cell_h = ph // n_rows

                    # 遮罩视图：模型 onGetPreview() 已乘好遮罩，不做额外合成

                    # 列标签已由模型 label strip 显示，不在图像上重复绘制
                    if '合并预览' in selected_preview_name:
                        pass
                    else:
                        for i in range(n_rows):
                            y0 = prev_start + i * cell_h

                            if n_cols == 5:
                                _fn_s = (cached_src_fnames[i] if i < len(cached_src_fnames) else '')
                                if _fn_s:
                                    _fn_s = os.path.basename(str(_fn_s))
                                    _draw_dynamic_text(final[y0:y0+cell_h, 0:cell_w], _fn_s, time.time() % 1000, 'bottom')
                                _fn_d = (cached_dst_fnames[i] if i < len(cached_dst_fnames) else '')
                                if _fn_d:
                                    _fn_d = os.path.basename(str(_fn_d))
                                    _draw_dynamic_text(final[y0:y0+cell_h, 2*cell_w:3*cell_w], _fn_d, time.time() % 1000, 'bottom')
                                if cached_src_loss:
                                    _draw_dynamic_text(final[y0:y0+cell_h, cell_w:2*cell_w], cached_src_loss, time.time() % 1000, 'bottom')
                                if cached_dst_loss:
                                    _draw_dynamic_text(final[y0:y0+cell_h, 3*cell_w:4*cell_w], cached_dst_loss, time.time() % 1000, 'bottom')
                            else:
                                # XSegLite: col1=filename, col4=per-sample loss
                                _fn = (cached_src_fnames[i] if i < len(cached_src_fnames) else '')
                                if _fn:
                                    _fn = os.path.basename(str(_fn))
                                    _draw_dynamic_text(final[y0:y0+cell_h, 0:cell_w], _fn, time.time() % 1000, 'bottom')
                                _cl = (cached_src_loss_vec[i] if i < len(cached_src_loss_vec) else None)
                                _sl = f'{_cl:.4f}' if _cl is not None else ''
                                if _sl:
                                    _draw_dynamic_text(final[y0:y0+cell_h, 3*cell_w:4*cell_w], _sl, time.time() % 1000, 'bottom')

                io.show_image(wnd_name, (final * 255).astype(np.uint8))
                is_showing = True

            key_events = io.get_key_events(wnd_name)
            key, chr_key, ctrl_pressed, alt_pressed, shift_pressed = key_events[-1] if len(key_events) > 0 else (0,0,False,False,False)

            if (key == ord('\n') or key == ord('\r') or key == 27) and not close_requested:
                # 回车 / Esc -> 请求保存并退出
                io.log_info('收到退出按键（Enter/Esc），正在保存并退出…')
                close_requested = True
                close_requested_time = time.time()
                update_preview = True
                s2c.put ( {'op': 'close'} )
            elif (not close_requested) and key == ord('s'):
                s2c.put ( {'op': 'save'} )
            elif (not close_requested) and key == ord('b'):
                s2c.put ( {'op': 'backup'} )
            elif (not close_requested) and key == ord('p'):
                if not is_waiting_preview:
                    is_waiting_preview = True
                    s2c.put ( {'op': 'preview'} )
            elif (not close_requested) and key == ord('l'):
                if show_last_history_iters_count == 10000:
                    show_last_history_iters_count = 50000
                elif show_last_history_iters_count == 50000:
                    show_last_history_iters_count = 100000
                elif show_last_history_iters_count == 100000:
                    show_last_history_iters_count = 0
                elif show_last_history_iters_count == 0:
                    show_last_history_iters_count = 10000
                update_preview = True
            elif (not close_requested) and key == ord(' '):
                selected_preview = (selected_preview + 1) % len(previews)
                update_preview = True

            # WebUI 远程控制事件
            if _webui is not None:
                if _webui.is_close_requested() and not close_requested:
                    io.log_info('收到WebUI退出请求，正在保存并退出…')
                    close_requested = True
                    close_requested_time = time.time()
                    update_preview = True
                    _webui.clear_close_request()
                    _webui.clear_save_request()  # close already saves, avoid redundant save op
                    s2c.put({'op': 'close'})
                elif _webui.is_save_requested():
                    s2c.put({'op': 'save'})
                    _webui.clear_save_request()
                # WebUI 请求预览 → 立即清掉请求标记，触发训练线程生成新预览
                if _webui.is_preview_requested():
                    _webui.clear_preview_request()
                    if not is_waiting_preview:
                        is_waiting_preview = True
                        _webui_preview_pending = True
                        s2c.put({'op': 'preview'})

            try:
                io.process_messages(0.03)
            except KeyboardInterrupt:
                s2c.put ( {'op': 'close'} )

        io.destroy_all_windows()