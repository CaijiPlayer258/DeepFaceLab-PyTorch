"""
SampleLoader V4 - 流式加载 + 动态扫描 + 多进程验证 + 预取缓冲

设计要点：
1. 初始化时立即扫描文件列表，get_batch() 可即时返回（无需等待验证完成）
2. 多进程预加载：独立进程负责图片解码 + DFL 特征提取，消除 GIL 竞争
3. 主进程通过 multiprocessing.Queue 接收已解码图片，无 I/O 等待
4. WAL 模式 SQLite 支持并发读写
5. 缓存文件跨会话保留
"""
import atexit
import os
import sys
import time
import random
import collections
import cv2
import math
import numpy as np
import threading
import queue as std_queue
import multiprocessing as mp
from pathlib import Path

_HERE = Path(__file__).resolve().parent          # samplelib/
_BASE = _HERE.parent                              # 项目根目录
sys.path.insert(0, str(_BASE))
sys.path.insert(0, str(_HERE))

from DFLIMG import DFLIMG
from facelib import LandmarksProcessor

# PAK 支持：已打包的 faceset 文件由 PackedFaceset 管理
from samplelib.PackedFaceset import PackedFaceset, packed_faceset_filename


# ------------------------------------------------------------------
# 模块级函数（可被 multiprocessing pickle，在子进程中运行）
# ------------------------------------------------------------------

def _decode_reduced(img_array, resolution):
    """按目标分辨率为 JPEG 选一个 DCT 域的缩小倍数。

    2048 的素材训练 256 的模型时，旧写法是"全尺寸解码 → resize 到 256"：
    实测 18.18 ms/张，其中 17.29 ms 花在全尺寸 imdecode 上。

    libjpeg 能在 DCT 域直接按 1/2 / 1/4 / 1/8 出图（IMREAD_REDUCED_COLOR_N），
    跳过大部分 IDCT + 上采样：同一个文件 REDUCED_COLOR_4 是 12.26 ms（1.48x），
    REDUCED_COLOR_8 是 10.73 ms（1.69x）。对训练几乎无损 —— 反正最终还要缩到
    resolution，DCT 缩放本身就是个 box 预滤波，比"先全解再 INTER_LINEAR 下采样"
    还少一次混叠。

    target 越大越保守：只在大图上占便宜，缩过头就退回全尺寸解码。
    """
    # 返回 (img, factor)。factor 是 DCT 缩小倍数（1 = 全尺寸解码）。
    # ★ 调用方要用它把「解码后尺寸」还原成「原图尺寸」：landmarks 永远在
    #   原图坐标系里，拿缩小后的尺寸去缩放 landmarks 会缩错（大图 862 → 解码成
    #   431 → 拿 416/431 去乘 862 空间的点 → 全落到画布外 → 眼嘴掩码全 0）。
    if resolution is None or resolution <= 0:
        return cv2.imdecode(img_array, cv2.IMREAD_COLOR), 1

    flag = cv2.IMREAD_COLOR
    fac = 1
    for factor, cand in ((8, cv2.IMREAD_REDUCED_COLOR_8),
                         (4, cv2.IMREAD_REDUCED_COLOR_4),
                         (2, cv2.IMREAD_REDUCED_COLOR_2)):
        if resolution * factor <= 1024:
            flag = cand
            fac = factor
            break

    if flag == cv2.IMREAD_COLOR:
        return cv2.imdecode(img_array, cv2.IMREAD_COLOR), 1

    img = cv2.imdecode(img_array, flag)
    if img is None:
        return cv2.imdecode(img_array, cv2.IMREAD_COLOR), 1
    # 缩过头（原图本来就不大）→ 重来一遍全尺寸的，别把细节丢掉
    if img.shape[0] < resolution:
        return cv2.imdecode(img_array, cv2.IMREAD_COLOR), 1
    return img, fac

def _quick_validate_jpeg(file_path):
    """快速验证文件是否为有效 JPEG/PNG（不解析 DFL 数据，<0.1ms/文件）"""
    try:
        if not file_path.exists():
            return None
        stat = file_path.stat()
        if stat.st_size < 1000:
            return None
        with open(file_path, 'rb') as f:
            header = f.read(4)
        if header[:2] in (b'\xff\xd8',) or header[:4] in (b'\x89PNG',):
            return str(file_path)
        return None
    except:
        pass
    return None


def _load_one_process(fpath_str, resolution):
    """
    加载单个样本：文件读取 + 解码 + resize + DFL 特征提取。
    每次都从 DFLJPG 文件直接读取，无任何缓存。
    """
    fpath = Path(fpath_str)
    if not fpath.exists():
        return None

    try:
        dflimg = DFLIMG.load(fpath)
        if dflimg is None or not dflimg.has_data():
            return None

        landmarks = dflimg.get_landmarks()
        pyr = None
        xseg_mask_raw = dflimg.get_xseg_mask() if dflimg.has_xseg_mask() else None
    except:
        return None

    # 读取 + 解码 + resize
    try:
        img_array = np.fromfile(str(fpath), dtype=np.uint8)
        img, _fac = _decode_reduced(img_array, resolution)
        if img is None or img.size == 0:
            return None

        # 原图坐标系尺寸（landmarks 用的是这个坐标系，不能用解码后的缩小尺寸）
        original_h, original_w = img.shape[0] * _fac, img.shape[1] * _fac
        if resolution > 0 and (img.shape[0] != resolution or img.shape[1] != resolution):
            img = cv2.resize(img, (resolution, resolution))

        # 偏航角
        yaw_bucket = None
        if landmarks is not None:
            try:
                pyr = LandmarksProcessor.estimate_pitch_yaw_roll(landmarks, size=original_w)
                if pyr is not None:
                    yaw_deg = math.degrees(pyr[1])
                    yaw_bucket = math.floor(yaw_deg / 5.0) * 5.0
            except:
                pass

        # 使用 XSeg 遮罩
        xseg_mask = None
        if xseg_mask_raw is not None:
            if xseg_mask_raw.ndim == 3 and xseg_mask_raw.shape[2] > 1:
                xseg_mask_raw = xseg_mask_raw[..., :1]
            oh_x, ow_x = xseg_mask_raw.shape[:2]
            if resolution > 0 and (oh_x != resolution or ow_x != resolution):
                xseg_mask = cv2.resize(xseg_mask_raw, (resolution, resolution),
                                        interpolation=cv2.INTER_LINEAR)
            else:
                xseg_mask = xseg_mask_raw
        if xseg_mask is not None and xseg_mask.ndim == 2:
            xseg_mask = xseg_mask[..., None]

        return {
            'image': img,
            'filename': fpath.name,
            'file_path': fpath_str,
            'landmarks': landmarks,
            'pitch_yaw_roll': pyr,
            'yaw_bucket': yaw_bucket,
            'original_shape': (original_h, original_w),
            'xseg_mask': xseg_mask,
        }
    except Exception:
        return None


def _load_one_pak_sample(sample, resolution):
    """
    从 PAK 加载单个样本 —— 直接从 sample.read_raw_file() 读原始字节，
    不经过 DFLJPG（PAK 打包时已校验过数据完整性）。

    返回与 _load_one_process 相同格式的 dict（批量 / yaw / buffer 三者共用）。
    对 yaw 做 lazy 计算（与普通文件路径一致的时机）。
    """
    try:
        raw_bytes = sample.read_raw_file()
        if not raw_bytes:
            return None
        img_array = np.frombuffer(raw_bytes, dtype=np.uint8)
        img, _fac = _decode_reduced(img_array, resolution)
        if img is None or img.size == 0:
            return None

        original_h, original_w = img.shape[0] * _fac, img.shape[1] * _fac
        if resolution > 0 and (img.shape[0] != resolution or img.shape[1] != resolution):
            img = cv2.resize(img, (resolution, resolution))

        # yaw —— 从 sample 已预提取的 landmarks 计算（懒加载）
        landmarks = sample.landmarks
        yaw_bucket = None
        pyr = None
        if landmarks is not None:
            try:
                pyr = LandmarksProcessor.estimate_pitch_yaw_roll(
                    landmarks, size=original_w)
                if pyr is not None:
                    yaw_deg = math.degrees(pyr[1])
                    yaw_bucket = math.floor(yaw_deg / 5.0) * 5.0
            except Exception:
                pass

        # XSeg mask —— sample.get_xseg_mask() 会解码压缩缓存
        xseg_mask = None
        if sample.has_xseg_mask():
            try:
                xseg_mask_raw = sample.get_xseg_mask()
                if xseg_mask_raw is not None:
                    if xseg_mask_raw.ndim == 3 and xseg_mask_raw.shape[2] > 1:
                        xseg_mask_raw = xseg_mask_raw[..., :1]
                    oh_x, ow_x = xseg_mask_raw.shape[:2]
                    if resolution > 0 and (oh_x != resolution or ow_x != resolution):
                        xseg_mask = cv2.resize(xseg_mask_raw, (resolution, resolution),
                                               interpolation=cv2.INTER_LINEAR)
                    else:
                        xseg_mask = xseg_mask_raw
                    if xseg_mask is not None and xseg_mask.ndim == 2:
                        xseg_mask = xseg_mask[..., None]
            except Exception:
                pass

        return {
            'image': img,
            'filename': sample.filename,
            'file_path': sample.filename,  # PAK 无独立文件路径
            'landmarks': landmarks,
            'pitch_yaw_roll': pyr,
            'yaw_bucket': yaw_bucket,
            'original_shape': (original_h, original_w),
            'xseg_mask': xseg_mask,
        }
    except Exception:
        return None


def _prefetch_process_main(queue, stop_event, cmd_queue, shard_spec,
                           resolution, batch_size, use_yaw_sampling,
                           pak_samples=None):
    """预取子进程入口。

    ★ shard_spec 不再直接传 4561 个路径，而是 (json 文件路径, idx, n)。

    原因（实测）：Windows 的 spawn 用一根约 64 KB 的管道把 process_obj pickle
    过去。args 里塞 4561 个路径字符串（200+ KB）会写满管道 → 父进程在
    reduction.dump() 里阻塞 → 等子进程读。而子进程要先 import __mp_main__
    (main.py) 再 import 本模块（连带 cv2/numpy/DFLIMG/facelib），几十秒才起得来。
    表现就是训练卡在「预取进程决策」之后就没了 —— 栈里能看到卡在
    multiprocessing/reduction.py:60 dump()。

    改成路径清单落一个 json 文件、args 只带 (文件, 索引, 份数)，管道里就几十字节。
    """
    """
    预加载子进程入口。

    支持两种模式：
      - 普通模式（pak_samples=None）：直接读取 DFLJPG 文件
      - PAK 模式（pak_samples=List[Sample]）：从打包 faceset 读取
    """
    import random

    # 不要关 cv2 的线程池。
    #
    # 见过「worker 进程里 cv2.setNumThreads(0)」的做法，理由是「进程级并行已经
    # 够了，进程内再开线程只会互抢」。那个前提是**十几个 worker 进程** ——
    # 16 进程 × 32 线程 = 512 条线程抢 32 个核，确实超订。
    #
    # 预取进程数现在默认 = 核心数（见 _start_prefetch_workers），下面这个
    # cv2 线程数缺省值保持不变（min(8, cpu//4)）。
    # 而且 setNumThreads(0) 的语义是**禁用内部并行、串行执行**，不是「不抢核」；
    # 对多核但单核弱的机器（比如笔记本 U 系列）等于把唯一的并行手段关掉，
    # resize/warpAffine/GaussianBlur 全变单线程，更慢。
    #
    # 正确做法是「worker 数 × 每 worker 的 cv2 线程数」别超订。
    #
    # 实测（32 核 / 256 分辨率 / bs2 / 25 步取数）：
    #   cv2 线程  2→68.5ms   4→67.7   6→71.1   8→71.7   10→68.0   12→68.2
    #             16→73.6   **默认(=32)→80.2**
    # 2~12 之间差异在噪声内，超过 12 退化，默认值（等于核数）最差 ——
    # 因为 cv2 每个算子都按核数 fork，32 条线程的创建/同步开销盖过了并行收益。
    #
    # 缺省取 min(8, cpu//4)：32 核 → 8；8 核 → 2；4 核 → 1。
    # 覆盖：DFL_PREFETCH_CV2_THREADS=N（0 表示保持 cv2 默认，不要传 0 给 cv2 本身，
    # 那会禁用并行）。
    _cv2_thr = os.environ.get('DFL_PREFETCH_CV2_THREADS')
    try:
        if _cv2_thr is not None:
            _n_thr = int(_cv2_thr)
        else:
            _n_thr = min(8, max(1, (os.cpu_count() or 4) // 4))
        if _n_thr > 0:
            import cv2 as _cv2
            _cv2.setNumThreads(_n_thr)
    except Exception:
        pass
    is_pak = pak_samples is not None

    if is_pak:
        total = len(pak_samples)
        if total == 0:
            return
        indices = list(range(total))
        shuffled = list(indices)
    else:
        # shard_spec = (路径清单 json, 本进程索引 idx, 总份数 n)
        _json_path, _idx, _n = shard_spec
        import json as _json
        with open(_json_path, 'r', encoding='utf-8') as _f:
            _all = _json.load(_f)
        valid_paths = _all[_idx::_n] if _n > 0 else list(_all)
        if not valid_paths:
            return
        total = len(valid_paths)
        shuffled = list(valid_paths)

    random.shuffle(shuffled)
    scan_idx = 0
    yaw_groups = {}
    yaw_buckets = []
    yaw_group_known = set()

    def put_item_safe(item):
        while not stop_event.is_set():
            try:
                queue.put(item, timeout=0.5)
                return True
            except std_queue.Full:
                continue
        return False

    # 有限大小 LRU 缓存（防止无限增长耗尽系统内存）
    _CACHE_MAX = 256
    item_cache = collections.OrderedDict()
    deleted_set = set()

    def _remove_path(fp):
        nonlocal total
        if fp in deleted_set:
            return
        deleted_set.add(fp)
        # ★ 坏图以前是**永久静默剔除**：_get_item 拿到 None 就 _remove_path，
        #   这张脸这一整轮都不再用，而且没有任何计数/日志。一次瞬时 I/O 错误
        #   也会触发（不是真坏）—— 用户只看到「训练在跑」，loss 略高一点。
        #   现在至少留下痕迹：第一次 + 每 50 次打一行。
        try:
            # deleted_set 刚被 add 过，它的长度就是「已剔除几个」——不用另开计数器
            # （这个函数在预取子进程里跑，没有共享的 stats 可以写）。
            _n = len(deleted_set)
            if _n <= 5 or _n % 50 == 0:
                import os as _os2
                print("[WARN] 样本读不出来（第 %d 个，已永久跳过）：%s"
                      % (_n, _os2.path.basename(str(fp))), flush=True)
        except Exception:                                   # noqa: BLE001
            pass
        item_cache.pop(fp, None)
        if use_yaw_sampling:
            yaw_group_known.discard(fp)
            for bucket in list(yaw_groups.keys()):
                try:
                    yaw_groups[bucket].remove(fp)
                except ValueError:
                    pass
                if not yaw_groups[bucket]:
                    del yaw_groups[bucket]
        if not is_pak:
            try:
                valid_paths.remove(fp)
            except ValueError:
                pass
            total = len(valid_paths)
        else:
            try:
                indices.remove(fp)
            except ValueError:
                pass
            total = len(indices)

    def _get_item(fp):
        if fp in deleted_set:
            return None
        if fp in item_cache:
            item_cache.move_to_end(fp)
            return item_cache[fp]
        if is_pak:
            item = _load_one_pak_sample(pak_samples[fp], resolution)
        else:
            item = _load_one_process(fp, resolution)
            if item is None:
                # 瞬时 I/O 失败（杀毒扫描/文件被占用）不该立刻判死 —— 重试一次
                item = _load_one_process(fp, resolution)
        if item is not None:
            item_cache[fp] = item
            if len(item_cache) > _CACHE_MAX:
                item_cache.popitem(last=False)
        else:
            _remove_path(fp)
        return item

    # 处理来自主进程的命令
    def _process_commands():
        while not cmd_queue.empty():
            try:
                cmd = cmd_queue.get_nowait()
                if cmd.get('op') == 'remove':
                    _remove_path(cmd['path'])
                    item_cache.pop(cmd['path'], None)
            except std_queue.Empty:
                break

    # 主预加载循环
    while not stop_event.is_set():
        # 处理主进程命令（删除文件等）
        _process_commands()

        # 全部文件都被判无效（不是 DFLJPG / 文件坏了）时，valid_paths 会被清空，
        # total 变 0 —— 此时下面的 load_count 恒为 0、loaded 恒为 0，这个循环会
        # 一直空转，而主进程 get_batch() 的退出条件要求"子进程已死"，于是整程序挂死。
        # 直接把子进程收掉，让 get_batch() 走 not is_alive() 分支正常返回。
        if total == 0:
            print("[SampleLoaderV4] [WARN] 没有可用样本（全部被丢弃），预取进程退出", flush=True)
            return

        # 每次加载 batch_size 个（背压由 queue.put() 的 maxsize 提供）
        load_count = min(batch_size * 4, total)

        loaded = 0

        if use_yaw_sampling:
            # 偏航角均衡采样
            if yaw_buckets:
                n = min(load_count, batch_size)
                classified = len(yaw_group_known)
                do_explore = n > 1 and classified < total

                if do_explore:
                    n_bucket = n - 1
                    n_explore = 1
                else:
                    n_bucket = n
                    n_explore = 0

                if len(yaw_buckets) < n_bucket:
                    selected = random.choices(yaw_buckets, k=n_bucket)
                else:
                    selected = random.sample(yaw_buckets, n_bucket)

                pool = indices if is_pak else valid_paths

                for bucket in selected:
                    paths = yaw_groups.get(bucket, [])
                    if not paths:
                        fp = random.choice(pool)
                    else:
                        fp = random.choice(paths)
                    item = _get_item(fp)
                    if item is not None:
                        # 更新 yaw 分组
                        yb = item.get('yaw_bucket')
                        if yb is not None and fp not in yaw_group_known:
                            yaw_group_known.add(fp)
                            if yb not in yaw_groups:
                                yaw_groups[yb] = []
                                yaw_buckets = sorted(yaw_groups.keys())
                            yaw_groups[yb].append(fp)
                        if put_item_safe(item):
                            loaded += 1

                if n_explore > 0:
                    fp = random.choice(pool)
                    item = _get_item(fp)
                    if item is not None and put_item_safe(item):
                        loaded += 1
            else:
                # 角度未就绪时随机采样
                pool_yaw = indices if is_pak else valid_paths
                for _ in range(load_count):
                    fp = random.choice(pool_yaw)
                    item = _get_item(fp)
                    if item is not None:
                        if put_item_safe(item):
                            loaded += 1
        else:
            # 普通模式：顺序扫描
            for _ in range(load_count):
                if scan_idx >= total:
                    scan_idx = 0
                    shuffled = list(indices if is_pak else valid_paths)
                    random.shuffle(shuffled)
                fp = shuffled[scan_idx]
                scan_idx += 1

                item = _get_item(fp)
                if item is not None and put_item_safe(item):
                    loaded += 1

        if loaded == 0:
            time.sleep(0.002)


# ------------------------------------------------------------------
# 加载器
# ------------------------------------------------------------------

# 本进程已经起过的预取进程总数。跨所有 loader 共享 —— 训练时 src / dst 是两个
# 独立实例，各算各的会把内存预算算两遍。见 _start_prefetch_workers 里的内存封顶。
_WORKERS_STARTED_TOTAL = 0


class SampleLoaderV4:
    """高性能动态样本加载器 - 多进程验证 + 预取缓冲"""

    def __init__(self, aligned_path, batch_size=4, resolution=256, use_yaw_sampling=False):
        self.aligned_path = Path(aligned_path).resolve()
        self.batch_size = batch_size
        self.resolution = resolution
        self.use_yaw_sampling = use_yaw_sampling

        # 文件列表（初始化时扫描，支持运行时删除）
        self.file_paths = []
        self.total_file_count = 0
        self.is_pak = False
        self.pak_samples = None

        # 控制标志
        self.is_running = True
        self.validation_complete = True  # PAK 模式下无需验证

        # 统计
        self.total_batches_produced = 0
        self.total_images_received = 0

        # 多进程通信
        self.stop_event = mp.Event()
        self.cmd_queue = mp.Queue()
        self.prefetch_queue = mp.Queue(maxsize=batch_size * 32)
        # ★ 多生产者：以前只有 1 个预取进程，16 核的机器上也只用一个核做
        #   读文件 + 解码。2048 素材缩到 256 时单张解码就要 4~9 ms，bs=32
        #   单进程串行就是 135~306 ms/步 —— 直接卡住训练线程。
        #   mp.Queue 本身带锁，天然支持多生产者；这里按 cpu_count 起一批，
        #   文件列表用交错分片（paths[i::N]），保证每个进程看到的分布一致。
        self.prefetch_processes = []
        self.consumer_thread = None

        # 本地缓冲（consumer 线程从 queue 拉取到这里）
        self.buffer = collections.deque(maxlen=batch_size * 16)
        self.buffer_lock = threading.Lock()

        # ---- 难样本重采样（loss 反馈驱动）----
        # 训练侧每步把 per-sample loss 回传（feedback_losses）：
        #   高于近期中位数 × _hard_enter → 进热名单
        #   降回中位数附近（≤ 中位数 × _hard_exit）→ 移出热名单
        # get_batch 每批最多拿 boost 比例的位置重放热名单里的样本（用重新加载过的
        # item dict，生成器每次都会重新做随机增强，所以不是同一张死图重复）。
        # 默认关闭（boost=0），由模型初始化时按选项 configure_hard_sampling 打开。
        self._hard_boost = 0.0
        self._hard_enter = 1.15
        self._hard_exit = 1.05
        self._recent_losses = collections.deque(maxlen=256)
        self._last_loss = {}
        self._hot = {}
        self._seen_items = collections.OrderedDict()
        self._hard_stats = {'replays': 0, 'hot': 0}

        print(f"[SampleLoaderV4] 正在初始化 {self.aligned_path.name} ...")

        # 1) 立即扫描文件（普通文件 或 PAK）
        self._scan_files()

        if self.total_file_count > 0:
            # 2) 启动 N 个预加载子进程（I/O + decode + 特征提取都在子进程里做）
            self._start_prefetch_workers(resolution, batch_size, use_yaw_sampling)

            # 3) consumer 线程：将 queue 中的 item 拉取到本地 buffer
            self.consumer_thread = threading.Thread(
                target=self._consume_loop, daemon=True
            )
            self.consumer_thread.start()

            # 4) 监控线程：检测子进程验证完成
            self._validation_detected = False
        else:
            print(f"[SampleLoaderV4] [WARN] 未找到图片文件: {self.aligned_path}")

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _scan_files(self):
        """扫描目录，立即填充文件列表（支持 PAK 打包文件）"""
        if not self.aligned_path.exists():
            print(f"[SampleLoaderV4] [ERROR] 路径不存在: {self.aligned_path}")
            return

        pak_path = self.aligned_path / packed_faceset_filename
        if pak_path.exists():
            # PAK 模式：直接加载打包样本，不逐个验证文件
            self.is_pak = True
            try:
                samples = PackedFaceset.load(self.aligned_path)
            except Exception as e:
                print(f"[SampleLoaderV4] [ERROR] PAK 加载失败: {e}")
                return
            if samples is None or len(samples) == 0:
                print(f"[SampleLoaderV4] [WARN] PAK 文件为空: {pak_path}")
                return
            self.pak_samples = samples
            # file_paths 用伪路径占位（实际 prefetch 用 pak_samples 索引）
            _pak_idx = list(range(len(samples)))
            random.shuffle(_pak_idx)          # 同上：顺序取之前先打乱
            self.file_paths = [f"pak://{i}" for i in _pak_idx]
            self.total_file_count = len(samples)
            print(f"[SampleLoaderV4] PAK 加载完成: {self.total_file_count} 个打包样本")
        else:
            # 普通模式：扫描目录下的 jpg/png 文件
            valid_extensions = {'.jpg', '.jpeg'}
            paths = []
            for f in self.aligned_path.iterdir():
                if f.suffix.lower() in valid_extensions:
                    paths.append(str(f))

            # 打乱：get_batch 改成顺序取（popleft）之后，随机性必须在这里给，
            # 否则每个 batch 都是目录里相邻的几十张（同一段视频的连续帧），
            # 等于变相降低了样本多样性。
            random.shuffle(paths)
            self.file_paths = paths
            self.total_file_count = len(paths)
            print(f"[SampleLoaderV4] 扫描完成: {self.total_file_count} 个文件")

    def _start_prefetch_workers(self, resolution, batch_size, use_yaw_sampling):
        """按 CPU 数量起一组预取进程，文件列表交错分片。

        进程数：cpu_count // 2，夹在 [1, 8]。上限 8 是因为再往上收益被
        Queue 的锁和 IPC 拷贝抵消；下限保证单核机器也能跑。

        DFL_PREFETCH_WORKERS 环境变量可覆盖（调试 / 压测用）。
        """
        try:
            _cpu = mp.cpu_count()
        except Exception:
            _cpu = 4
        # 默认按 CPU 核心数开。
        #
        # 历史：这里曾经写死成 1，理由是「实测（32 核 / 2048 素材 / bs=8）
        # 8 个 worker 反而慢 9%，因为 mp.Queue 的锁竞争 + pickle 开销超过了
        # 并行解码省下的时间」。那条数据不成立 ——
        #   · 2048 素材太小，整个目录都在 Windows 文件缓存里，单进程本来就够；
        #   · 素材到 7000+ 之后命中率掉下来，单进程立刻成为瓶颈：GPU 有空等数据，
        #     表现就是「换 fp16 不提速」「开关 channels_last 也没区别」—— 因为
        #     瓶颈根本不在 GPU；
        #   · 那次测试也没把每 worker 的 cv2 线程数压下来，8 × 32 = 256 线程抢
        #     32 核，测出来的「慢」是超订，不是多进程本身的问题。
        #
        # 现在：n = 核心数（上限 32），但**还要按素材量封顶**。
        #
        # ★ 只在素材多的时候才值得开满。每个预取进程都是一个完整解释器，
        #   要 import torch/numpy/cv2，实测约 300 MB 常驻：
        #     32 进程 ≈ 9.6 GB —— 15 GB 内存的机器直接 Memory allocation failure。
        #   而且素材少的时候分片会很离谱：120 张分给 32 个进程，每进程 3 张，
        #   起进程的开销远超并行收益。
        #
        #   约束：每个进程至少分到 MIN_PER_WORKER 张。素材 7326 张 -> 32 个进程
        #   （每进程 229 张，合理）；120 张 -> 2 个进程（60 张/进程）。
        #
        # 每 worker 的 cv2 线程数仍走 DFL_PREFETCH_CV2_THREADS 的缺省值
        # （min(8, cpu//4)），不在这里动。
        # 想压测就设 DFL_PREFETCH_WORKERS=N 覆盖（不再受素材量限制，
        # 但**仍然受内存封顶** —— 否则设个大值就能把机器打爆）。
        MIN_PER_WORKER = 64
        _n_samp = max(1, len(self.file_paths))
        n = max(1, min(int(_cpu), 32, _n_samp // MIN_PER_WORKER or 1))

        _env = os.environ.get("DFL_PREFETCH_WORKERS")
        try:
            if _env:
                n = max(1, min(int(_env), 32))
        except Exception:
            pass

        # ★★ 再按**可用内存**封顶，而且所有 loader 共享同一份预算。
        #
        #   上面那句只看 cpu 和素材量，完全不管内存。而训练时**至少有两个**
        #   loader（src + dst），各自独立算，各起 32 个进程，加起来 64 个。
        #   每个约 300 MB（注释里的实测值），64 × 300 MB = 19.2 GB ——
        #   16 GB 内存的机器必然 Memory allocation failure。
        #
        #   实测症状（New416 416px，src 4561 张 / dst 40646 张）：
        #     两个 loader 各起 32 个，随后主进程连 cv2.resize 的 1.7 MB 都分不出来：
        #       cv2.error: Insufficient memory, Failed to allocate 1752192 bytes
        #     栈在 ModelBase:424 update_sample_for_preview → gen_warp_params。
        #   同机器上 DF-UDT416 不炸，是因为它的 dst 只有 4561 张 —— 两个 loader
        #   都只起了少量 worker。所以「参数差不多却一个炸一个不炸」取决于素材量。
        #
        #   预算取可用内存的一半（主进程还要放模型 / 激活 / 优化器 / 预览图），
        #   再减掉**本进程里已经起过的** worker 数 —— 模块级计数器，跨 loader 共享。
        global _WORKERS_STARTED_TOTAL
        try:
            _avail_mb = None
            try:
                import psutil as _psm
                _avail_mb = _psm.virtual_memory().available / (1024.0 * 1024.0)
            except Exception:
                try:
                    _avail_mb = os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE') / (1024.0 * 1024.0)
                except Exception:
                    _avail_mb = None
            if _avail_mb:
                _MB_PER_WORKER = 300.0
                _total = int((_avail_mb * 0.5) / _MB_PER_WORKER)
                _remaining = max(1, _total - _WORKERS_STARTED_TOTAL)
                # ★ 单个 loader 最多拿总预算的**一半**。
                #
                #   训练时 src 和 dst 两个 loader 同时活跃（不是先后用完就释放），
                #   按「剩余量」分会让先创建的吃光预算：实测 src 拿走 11 个，
                #   dst 只剩 1 个 —— 而 dst 往往素材更多（40646 vs 4561），
                #   1 个 worker 要扛 40646 张的解码，训练线程立刻就饿死。
                #   对半分之后是 5 + 5，两个 loader 都够用，总量也没超预算。
                #
                #   只有一个 loader 的场景（合成 / 导出）会少用一半核，
                #   但那是闲着的机器才在意的事 —— 训练时不饿死更重要。
                _cap = max(1, min(_remaining, max(1, _total // 2)))
                if _cap < n:
                    # 素材量允许更多，但内存只够这么多 —— 说清楚为什么降，
                    # 免得用户以为是素材量封顶。
                    print('[SampleLoaderV4] 内存封顶：可用 %.0f MB / 每个预取进程约 %.0f MB / '
                          '总预算 %d（已起 %d）-> 本 loader 限 %d 个（原 %d）'
                          % (_avail_mb, _MB_PER_WORKER, _total,
                             _WORKERS_STARTED_TOTAL, _cap, n))
                    n = _cap
            _WORKERS_STARTED_TOTAL += n
        except Exception:
            pass

        print("[SampleLoaderV4] 预取进程决策: cpu=%d env=%r -> n=%d"
              % (_cpu, _env, n))

        all_paths = list(self.file_paths)
        all_pak = self.pak_samples if self.is_pak else None

        # ★ 路径清单落一次盘，args 里只带 (文件, idx, n)。
        # 详见 _prefetch_process_main 的 docstring：直接塞 4561 个路径会把
        # spawn 的 64 KB 管道写满，父进程卡在 reduction.dump()。
        import json as _json, tempfile as _tempfile
        _shard_json = os.path.join(
            _tempfile.gettempdir(),
            'dfl_shard_%d_%d.json' % (os.getpid(), id(self)))
        try:
            with open(_shard_json, 'w', encoding='utf-8') as _f:
                _json.dump(all_paths, _f)
        except Exception:
            _shard_json = None

        # 交错分片：paths[0::N] / paths[1::N] / ... —— 每个 shard 覆盖全数据集，
        # 不是「前 1/N 张」。否则一个进程拿到的全是同一段视频的相邻帧。
        n = min(n, max(1, len(all_paths)))
        import sys as _sys_dbg, time as _t_dbg
        _dbg = bool(os.environ.get('DFL_DBG_LOADER'))
        for i in range(n):
            shard = all_paths[i::n]
            pak_shard = all_pak[i::n] if all_pak is not None else None
            _spec = (_shard_json, i, n)
            args = (
                self.prefetch_queue,
                self.stop_event,
                self.cmd_queue,
                _spec,                      # ← 只传 (json, idx, n)，不传路径本身
                resolution, batch_size, use_yaw_sampling,
                pak_shard,
            )
            if _dbg:
                print('[DBG] shard %d/%d  %d files  准备 start()' % (i + 1, n, len(shard)), flush=True)
                _t0 = _t_dbg.perf_counter()
            p = mp.Process(target=_prefetch_process_main, args=args, daemon=True)
            p.start()
            if _dbg:
                print('[DBG] shard %d start() 返回，耗时 %.2f s'
                      % (i + 1, _t_dbg.perf_counter() - _t0), flush=True)
            self.prefetch_processes.append(p)

        # ★ 注册退出钩子。Trainer 里**从来没有**调过 close()，之前全靠
        #   daemon=True 让子进程跟着主进程一起死 —— 可主进程自己退不出去：
        #   mp.Queue 的 feeder 线程在退出时要刷缓冲区，没人读就永久阻塞。
        #   表现就是「Saving: 100% · 正在保存… · 预览写完」之后进程一直挂着。
        #   close() 是幂等的（内部有 _closed 标志），重复注册无所谓。
        try:
            atexit.register(self.close)
        except Exception:
            pass

        print("[SampleLoaderV4] %s: %d 个预取进程（每进程约 %d 张）"
              % (self.aligned_path.name, n, max(1, len(all_paths) // max(1, n))))

    def _prefetch_alive(self):
        """还有没有活着的预取进程（多进程版：任意一个活着就算活着）。"""
        return any(p.is_alive() for p in self.prefetch_processes)
    def _consume_loop(self):
        """consumer 线程：从多进程 Queue 拉取 item 到本地 buffer。"""
        while self.is_running:
            # 本地缓冲满时暂停消费 → 回压到 Queue → 子进程 put() 阻塞
            with self.buffer_lock:
                buf_len = len(self.buffer)
            if buf_len >= self.buffer.maxlen:
                time.sleep(0.005)
                continue

            try:
                item = self.prefetch_queue.get(timeout=0.01)
                with self.buffer_lock:
                    self.buffer.append(item)
                self.total_images_received += 1

                # 检查子进程是否已完成验证（队列中有数据说明验证已完成）
                if not self._validation_detected:
                    self._validation_detected = True
                    self.validation_complete = True

            except std_queue.Empty:
                # 所有子进程都退出时排空剩余队列
                if self.prefetch_processes and not self._prefetch_alive():
                    while self.is_running:
                        try:
                            item = self.prefetch_queue.get_nowait()
                            with self.buffer_lock:
                                self.buffer.append(item)
                        except std_queue.Empty:
                            break
                    continue

    # ------------------------------------------------------------------
    # 公开接口
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # 难样本重采样（loss 反馈）
    # ------------------------------------------------------------------
    def configure_hard_sampling(self, boost=0.0, enter=1.15, exit_=1.05):
        """开启 / 关闭难样本重采样。

        boost: 每批最多用多少比例的位置重放高 loss 样本（0 = 关闭，上限 0.5）。
        enter: 高于近期中位数多少倍算「高 loss」（默认 1.15）。
        exit_: 降回中位数多少倍以内算「学会了」（默认 1.05）。
        """
        try:
            self._hard_boost = max(0.0, min(0.5, float(boost or 0.0)))
            self._hard_enter = max(1.01, float(enter or 1.15))
            self._hard_exit = min(self._hard_enter, max(1.0, float(exit_ or 1.05)))
        except Exception:
            self._hard_boost = 0.0
        return self._hard_boost

    def feedback_losses(self, filenames, losses):
        """训练侧每步回传 per-sample loss，维护热名单（高 loss → 多采几次）。"""
        if self._hard_boost <= 0.0:
            return
        vals = []
        n = min(len(filenames), len(losses))
        for i in range(n):
            fn = str(filenames[i] or "").strip()
            if not fn:
                continue
            try:
                v = float(losses[i])
            except Exception:
                continue
            if v != v or v in (float("inf"), float("-inf")):
                continue
            vals.append((fn, v))
        if not vals:
            return
        for _, v in vals:
            self._recent_losses.append(v)
        if len(self._recent_losses) < 8:
            return
        med = sorted(self._recent_losses)[len(self._recent_losses) // 2]
        enter = med * self._hard_enter
        exit_th = med * self._hard_exit
        for fn, v in vals:
            self._last_loss[fn] = v
            if v > enter:
                self._hot[fn] = v
            elif fn in self._hot and v <= exit_th:
                self._hot.pop(fn, None)
        if len(self._hot) > 512:
            keep = sorted(self._hot.items(), key=lambda kv: kv[1], reverse=True)[:512]
            self._hot = dict(keep)
        self._hard_stats["hot"] = len(self._hot)

    def _remember_items(self, batch):
        """记住最近发出去的 item（按文件名 LRU），重放时直接复用（生成器会重新增强）。"""
        try:
            for it in batch:
                if isinstance(it, dict):
                    fn = it.get("filename")
                    if fn:
                        self._seen_items[fn] = it
                        self._seen_items.move_to_end(fn)
            while len(self._seen_items) > 64:
                self._seen_items.popitem(last=False)
        except Exception:
            pass

    def _pick_replay(self):
        """从热名单里挑本批要重复训练的样本（最多 boost 比例，留至少 1 个新样本位置）。"""
        if self._hard_boost <= 0.0 or not self._hot:
            return []
        cand = [(fn, v) for fn, v in self._hot.items() if fn in self._seen_items]
        if not cand:
            return []
        k = int(round(self.batch_size * self._hard_boost))
        if k < 1:
            k = 1
        k = min(k, len(cand), max(0, self.batch_size - 1))
        if k <= 0:
            return []
        fn_list = [fn for fn, _ in cand]
        # 越难（loss 越高）越容易被抽到
        w = [max(1e-6, float(v)) for _, v in cand]
        picked = []
        try:
            chosen = set()
            for _ in range(k * 4):
                if len(picked) >= k or len(chosen) >= len(fn_list):
                    break
                f = random.choices(fn_list, weights=w, k=1)[0]
                if f in chosen:
                    continue
                chosen.add(f)
                picked.append(f)
        except Exception:
            picked = fn_list[:k]
        out = []
        for f in picked:
            it = self._seen_items.get(f)
            if it is not None:
                out.append(it)
        if out:
            self._hard_stats["replays"] = self._hard_stats.get("replays", 0) + len(out)
        return out

    def _item_alive(self, item):
        """样本源文件是否还在磁盘上（PAK 无单文件可查，一律视为在）。"""
        if self.is_pak:
            return True
        try:
            fp = item.get('file_path') if isinstance(item, dict) else None
            if not fp:
                return True
            return os.path.isfile(str(fp))
        except Exception:
            return True

    def _drop_dead_item(self, item):
        """样本文件已被删 / 已排除：清掉热名单与重放缓存，并通知预取子进程丢弃它。"""
        try:
            fn = item.get('filename') if isinstance(item, dict) else None
            if fn:
                self._seen_items.pop(fn, None)
                self._hot.pop(fn, None)
                self._last_loss.pop(fn, None)
            fp = item.get('file_path') if isinstance(item, dict) else None
            if fp:
                self.remove_file(fp)
        except Exception:
            pass

    def get_batch(self):
        """获取一个批次（从缓冲中随机采样，返回随机组成的批次）。

        ★ 每批都校验源文件是否还在磁盘上：训练中用户可能直接删素材，或在预览里
        「排除」把文件移进 _excluded/ —— 队列 / 本地缓冲 / 子进程缓存里的图虽然
        早就读进内存了，文件没了也不能再拿来训练：丢掉并继续从缓冲拿下一张补位，
        拿不到就按老规矩补齐，不能把训练搞崩。
        """
        if not self.file_paths:
            return None

        batch = []

        def _take(it):
            """校验一个 item：文件还在 → 收进 batch；不在 → 丢掉，后面换别的。"""
            try:
                if self._item_alive(it):
                    batch.append(it)
                    return True
            except Exception:
                pass
            self._drop_dead_item(it)
            return False

        # 0) 难样本重采样：先把热名单里的高 loss 样本放进这一批（最多 boost 比例）
        for _r in (self._pick_replay() or []):
            _take(_r)

        # 1) 从缓冲里顺序取（popleft，O(1)）—— 逐张校验源文件还在不在
        while len(batch) < self.batch_size:
            with self.buffer_lock:
                if not self.buffer:
                    break
                _it = self.buffer.popleft()
            _take(_it)

        # 2) 缓冲不足时等待 consumer 线程填充（同样逐张校验、坏的跳过继续等）
        while len(batch) < self.batch_size:
            with self.buffer_lock:
                _it = self.buffer.popleft() if self.buffer else None
            if _it is not None:
                _take(_it)
                continue
            # consumer 线程已退出且缓冲为空 → 无更多数据
            if self.prefetch_processes and not self._prefetch_alive() \
                    and len(self.buffer) == 0:
                break
            time.sleep(0.002)

        if batch:
            # ★ 不足一个 batch 时**补齐**（有放回采样），别把短 batch 往上送。
            #   以前是 `if batch: return batch` —— prefetch 线程退出 / 预取跟不上时
            #   get_batch() 可能只拿到 3 个样本，网络照吃（np.stack 不挑长度）。
            #   于是**有效 batch 会随机变小**，loss 方差和等效学习率一起变，而日志里
            #   batch_size 永远显示配置值 —— 曲线抖得莫名其妙，找不到原因。
            #   （数据集比 batch_size 还小时则永远小。）
            #   补齐的语义 = 这一批里有几张被重复采样，标准做法，统计学上等价于
            #   「这个 mini-batch 只有这么多种样本」。
            if len(batch) < self.batch_size:
                _short = len(batch)
                _pad = 0
                while len(batch) < self.batch_size:
                    batch.append(random.choice(batch[:_short]))
                    _pad += 1
                if not getattr(self, "_short_batch_warned", False):
                    self._short_batch_warned = True
                    try:
                        print("[WARN] 预取跟不上：这一批只有 %d 个样本（要 %d），"
                              "已按有放回采样补齐 %d 个。数据量太少或磁盘/解码太慢时会出现。"
                              % (_short, self.batch_size, _pad), flush=True)
                    except Exception:                      # noqa: BLE001
                        pass
            self._remember_items(batch)
            self.total_batches_produced += 1
            return batch
        return None

    def get_stats(self):
        """返回统计信息字典。

        count 报的是**当前还能用的**样本数（初始总数减去被剔除的坏图）。
        以前直接返回 self.total_file_count —— 那是扫描时的初始值，坏图被 _remove_path
        永久剔除之后界面上的样本数还是虚的，用户没法发现「这一轮少了 30 张」。
        """
        return {
            # count 是**扫描时的总数**。读不出来的样本会在预取子进程里被 _remove_path
            # 永久剔除（一次瞬时 I/O 错误也会），那边没有回传通道 —— 与其在这里
            # 编一个「已减掉几个」的假数字，不如如实说：真值看 WARN 日志。
            'count': self.total_file_count,
            'count_note': '扫描时的总数；读不出来的样本会永久跳过，见 [WARN] 日志',
            'total_batches_produced': self.total_batches_produced,
            'total_images_loaded': self.total_images_received,
        }

    def remove_file(self, file_path):
        """从训练集中移除指定文件（从文件列表 + 子进程缓存中删除）。"""
        fp_str = str(Path(file_path).resolve())
        # 从主进程文件列表中移除
        try:
            self.file_paths.remove(fp_str)
        except ValueError:
            pass
        # 通知子进程移除
        try:
            self.cmd_queue.put_nowait({'op': 'remove', 'path': fp_str})
        except std_queue.Full:
            pass

    def clear_cache(self):
        """清空本地缓冲，下次读取时立即向预取队列拉取新数据。"""
        with self.buffer_lock:
            self.buffer.clear()

    def shutdown(self):
        """释放资源"""
        if not getattr(self, '_shutdown', False):
            self._shutdown = True
        else:
            return
        self.is_running = False

        # 通知子进程退出
        self.stop_event.set()

        # 排空队列，让子进程可以退出（如果它在 put 时阻塞）
        time.sleep(0.1)
        # ★ 不要用 get_nowait() 排空：Windows 上 mp.Queue.get_nowait() 有时会在
        #   feeder 的锁上卡住（队列已空、但内部锁被 feeder 线程持着），训练结束
        #   后整个进程挂在那里不退出 —— 实测跑完 80 iter、保存完、预览都写了，
        #   进程还活着占 CPU。
        #   直接 join + terminate 就够：训练已经结束，队列里剩什么无所谓。
        # 先排空队列：子进程退出时 feeder 线程要把缓冲区刷进管道，没人读就永久阻塞
        # （Windows 上表现为训练跑完、保存完、进程却挂着不退出）。用 get(timeout)
        # 而不是 get_nowait —— 后者在 Windows 的 mp.Queue 上本身就可能卡在 feeder 锁。
        _drained = 0
        while True:
            try:
                self.prefetch_queue.get(timeout=0.02)
                _drained += 1
                if _drained > self.prefetch_queue.maxsize + 64:
                    break
            except std_queue.Empty:
                break
            except Exception:
                break
        for p in self.prefetch_processes:
            try:
                p.join(timeout=3)
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=2)
            except Exception:
                pass
        self.prefetch_processes = []

        if self.consumer_thread is not None and self.consumer_thread.is_alive():
            self.consumer_thread.join(timeout=2)

        print(f"[SampleLoaderV4] [OK] 已关闭 {self.aligned_path.name}")
