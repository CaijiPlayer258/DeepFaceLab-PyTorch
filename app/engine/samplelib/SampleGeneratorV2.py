"""
SampleGeneratorV2 - V2 样本生成器

从 SampleLoaderV4 获取批次，应用所有 SampleProcessor 数据增强，
输出与原始 pipeline 兼容的批次数据。

设计要点：
1. 输入：SampleLoaderV4.get_batch() 返回的批次（已解码图片，list of dicts）
2. 处理：完全复现 SampleProcessor.process() 的变换逻辑
3. 输出：与原始 SampleGeneratorFace 格式一致的 numpy 数组列表
4. 不包含偏航角均衡采样（由 SampleLoaderV4 完成）
"""

import os
import time

import cv2
import numpy as np

from core import imagelib
from facelib import LandmarksProcessor
from samplelib.SampleGeneratorBase import SampleGeneratorBase
from samplelib.SampleProcessor import SampleProcessor


class SampleGeneratorV2(SampleGeneratorBase):
    """
    V2 样本生成器，封装 SampleLoaderV4 并应用完整的样本处理管线。

    继承自 SampleGeneratorBase，可直接用于训练 pipeline。

    Args:
        loader: SampleLoaderV4 实例（或实现了 get_batch() 的对象）
        sample_process_options: SampleProcessor.Options 实例
        output_sample_types: list[dict]，与 SampleProcessor 格式一致
        resolution: int，输出分辨率
        debug: bool，是否启用调试模式（跳过 normalize_tanh）
        ct_loader: SampleLoaderV4 | None，用于色彩迁移的配对加载器。
                   当输出类型使用 ct_mode 时，生成器会自动从 ct_loader
                   获取配对批次用于色彩迁移。

    Note:
        色彩迁移（ct_mode）使用时通过 ct_loader 获取配对样本，
        不同于旧的 SampleGeneratorFace 的 random_ct_samples_path 方式。
    """

    def __init__(self, loader, sample_process_options, output_sample_types,
                 resolution=256, debug=False, ct_loader=None, xseg_augment=False):
        batch_size = getattr(loader, 'batch_size', 1)
        self.initialized = False
        super().__init__(debug, batch_size=batch_size)
        self.loader = loader
        self.sample_process_options = sample_process_options
        self.output_sample_types = output_sample_types
        self.resolution = resolution
        self.debug = debug
        self.xseg_augment = xseg_augment
        self.ct_loader = ct_loader
        self._last_filenames = []

        # ---- 增强流水线：和 GPU 计算重叠 ----
        #
        # 以前 generate_next() 是「取批次 → 在主线程算完增强 → 返回」，GPU 在这段
        # 200ms 里完全空转；而 GPU 自己算的那 300ms 里，训练线程又在等它。两段
        # 串行，500ms/步，GPU 利用率只有 60%。
        #
        # 现在改成「拿上一批已经算好的结果，同时把下一批丢给后台线程」——
        # CPU 的增强和 GPU 的前反向就**同时**跑了。用线程而不是进程：
        # cv2.warpAffine / resize / numpy 都释放 GIL，没有全局锁争用，而且省掉
        # 每步 30MB 的跨进程 pickle（那是多进程方案在这里不划算的原因）。
        from concurrent.futures import ThreadPoolExecutor
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="aug")
        self._aug_fut = None
        self._primed = False
        self._aug_ms = []          # 最近几次增强耗时（毫秒），诊断用
        self._waited_ms = 0.0      # 上一次等后台结果等了多久（≈0 说明重叠成功）

        if getattr(loader, 'total_file_count', 0) > 0:
            self.initialized = True

    # ------------------------------------------------------------------
    # SampleGeneratorBase 接口
    # ------------------------------------------------------------------

    def is_initialized(self):
        return self.initialized

    def close(self):
        ex = getattr(self, "_executor", None)
        if ex is not None:
            self._executor = None
            try:
                ex.shutdown(wait=False)
            except Exception:
                pass
        if hasattr(self, 'loader') and self.loader is not None:
            try:
                self.loader.shutdown()
            except Exception:
                pass
        if hasattr(self, 'ct_loader') and self.ct_loader is not None:
            try:
                self.ct_loader.shutdown()
            except Exception:
                pass

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def get_last_filenames(self):
        """返回最近一批的样本文件名列表。"""
        return self._last_filenames

    # ------------------------------------------------------------------
    # 公共接口
    # ------------------------------------------------------------------

    def __next__(self):
        return self.generate_next()

    def generate_next(self, paired_batch=None):
        """
        获取下一个批次并处理。

        Args:
            paired_batch: list[dict] | None，配对的原始批次数据（覆盖 ct_loader）。
                          当提供此参数时，优先使用它而非 ct_loader。

        Returns:
            list[np.ndarray] | None:
                每个输出类型对应一个数组，形状为 (batch_size, H, W, C) 或
                (batch_size, C, H, W)（当 data_format='NCHW' 时）。
                若加载器无数据则返回 None。
        """
        if not self.is_initialized():
            return None

        # 1) 取上一批**已经算好**的增强结果（GPU 算上一步时后台线程就做完了）
        prev = None
        prev_fnames = []
        if self._aug_fut is not None:
            _t0 = time.perf_counter()
            try:
                _res = self._aug_fut.result()
                if isinstance(_res, tuple) and len(_res) == 2:
                    prev, prev_fnames = _res
                else:
                    prev = _res
            except Exception as _e:
                # 以前这里静默吞掉 → prev=None → 上层报「生成器返回空数据」，
                # 真正炸在哪一步（哪张样本）完全看不到。现在打日志。
                import traceback as _tb
                print('[WARN] 样本增强失败（这一批作废，重算下一批）：%s' % str(_e)[:300], flush=True)
                _tb.print_exc()
                prev = None
            self._waited_ms = (time.perf_counter() - _t0) * 1000.0
            self._aug_fut = None

        # ★ 训练前再校验一次源文件还在不在：这批增强结果是提前一步算好的，
        #   loader.get_batch 取数时校验过一次，但文件可能在这一步之间被删/被预览「排除」。
        #   有文件没了就整批作废（prev=None），下面会立刻从 loader 重新取一批新样本。
        if prev is not None and prev_fnames:
            try:
                _ap = getattr(self.loader, 'aligned_path', None)
                if _ap is not None and not getattr(self.loader, 'is_pak', False):
                    for _fn in prev_fnames:
                        if _fn and not os.path.isfile(os.path.join(str(_ap), str(_fn))):
                            prev = None
                            prev_fnames = []
                            break
            except Exception:
                pass

        # 2) 立刻取下一批原始样本，丢给后台线程
        batch = self.loader.get_batch()
        # 没批也没上一批 → 预取可能一时跟不上，等一下重试，别把 None 直接交上去
        _wait = 0
        while (not batch or len(batch) == 0) and prev is None and _wait < 60:
            _wait += 1
            time.sleep(0.05)
            batch = self.loader.get_batch()
        if not batch or len(batch) == 0:
            if prev is not None:
                self._last_filenames = prev_fnames
            return prev

        ct_batch = paired_batch
        if ct_batch is None and self.ct_loader is not None:
            ct_batch = self.ct_loader.get_batch()

        ex = getattr(self, "_executor", None)
        if not self._primed or ex is None or prev is None:
            # 第一次没有「上一批」可拿，只能同步算这一批 ——
            # 但**同时**要把下一批排进后台，否则第二次进来 _aug_fut 还是 None，
            # 会返回 None 让上层报「生成器返回空数据」。
            self._primed = True
            _t0 = time.perf_counter()
            out, out_fnames = self._process_batch_ex(batch, paired_batch=ct_batch)
            self._aug_ms.append((time.perf_counter() - _t0) * 1000.0)
            if len(self._aug_ms) > 64:
                del self._aug_ms[:32]
            if ex is not None:
                nxt = self.loader.get_batch()
                if nxt:
                    nct = self.ct_loader.get_batch() if self.ct_loader is not None else None
                    self._aug_fut = ex.submit(self._process_batch_ex, nxt, nct)
            self._last_filenames = out_fnames
            return out

        self._aug_fut = ex.submit(self._process_batch_ex, batch, ct_batch)
        self._last_filenames = prev_fnames
        return prev

    # ------------------------------------------------------------------
    # 批处理核心
    # ------------------------------------------------------------------

    def _process_batch_ex(self, batch, paired_batch=None):
        """同 _process_batch，但同时返回这批样本的文件名。

        文件名由**主线程**在拿到这一批结果时写进 _last_filenames —— 以前是在后台
        增强线程里写，返回上一批的同时下一批正在后台跑，会互相覆盖导致
        「loss 向量 ↔ 文件名」错位。
        """
        fnames = [item.get('filename', '') for item in batch]
        out = self._process_batch(batch, paired_batch=paired_batch)
        return out, fnames

    def _process_batch(self, batch, paired_batch=None):
        """处理整个批次，返回每输出类型堆叠后的数组列表。

        Args:
            paired_batch: list[dict] | None，配对批次的原始数据。
                          用于色彩迁移参考。
        """
        SPST = SampleProcessor.SampleType
        SPFMT = SampleProcessor.FaceMaskType

        per_type = [[] for _ in self.output_sample_types]

        for idx, item in enumerate(batch):
            sample_rnd_seed = np.random.randint(0x80000000)

            # 预计算 warp_params（同一样本所有输出类型复用）
            rnd_state_shared = np.random.RandomState(sample_rnd_seed)
            warp_rnd_state_shared = np.random.RandomState(sample_rnd_seed)
            shared_warp_params = imagelib.gen_warp_params(
                self.resolution,
                self.sample_process_options.random_flip,
                rotation_range=self.sample_process_options.rotation_range,
                scale_range=self.sample_process_options.scale_range,
                tx_range=self.sample_process_options.tx_range,
                ty_range=self.sample_process_options.ty_range,
                rnd_state=rnd_state_shared,
                warp_rnd_state=warp_rnd_state_shared,
            )

            # 延迟预计算 hull mask（FULL_FACE 和 EYES_MOUTH 复用）
            shared_hull_mask = None

            # 获取配对图像用于色彩迁移
            paired_img = None
            if paired_batch is not None and idx < len(paired_batch):
                pb_item = paired_batch[idx]
                if isinstance(pb_item, dict):
                    paired_img = pb_item.get('image')

            for out_idx, opts in enumerate(self.output_sample_types):
                sample_type = opts.get('sample_type')

                if sample_type == SPST.FACE_IMAGE:
                    xseg_mask = item.get('xseg_mask')
                    out = self._process_face_image(item, opts, sample_rnd_seed,
                                                    shared_warp_params,
                                                    paired_img=paired_img,
                                                    xseg_mask=xseg_mask)
                elif sample_type == SPST.FACE_MASK:
                    f_mask_type = opts.get('face_mask_type', SPFMT.NONE)
                    if f_mask_type in (SPFMT.FULL_FACE, SPFMT.EYES_MOUTH) \
                            and shared_hull_mask is None:
                        shared_hull_mask = self._compute_hull_mask(item)
                    out = self._process_face_mask(item, opts, sample_rnd_seed,
                                                   shared_warp_params, shared_hull_mask)
                else:
                    continue

                per_type[out_idx].append(out)

        return [np.stack(arr, axis=0) for arr in per_type]

    # ------------------------------------------------------------------
    # FACE_IMAGE 处理
    # ------------------------------------------------------------------

    def _process_face_image(self, item, opts, sample_rnd_seed,
                             precomputed_warp_params=None, paired_img=None,
                             xseg_mask=None):
        """处理 FACE_IMAGE 类型：色彩迁移 → HSV → warp/flip → 通道转换。"""
        SPCT = SampleProcessor.ChannelType

        img_u8 = item['image']

        # 转为 float32 [0, 1]（融合转换与缩放，单次遍历）
        img = np.multiply(img_u8, 1.0/255.0, dtype=np.float32)

        # 随机参数
        rnd_shift = opts.get('rnd_seed_shift', 0)
        warp_rnd_shift = opts.get('warp_rnd_seed_shift', rnd_shift)
        rnd_state = np.random.RandomState(sample_rnd_seed + rnd_shift)

        # 使用预计算的 warp_params（所有输出类型共享）
        if precomputed_warp_params is not None:
            warp_params = precomputed_warp_params
        else:
            warp_rnd_state = np.random.RandomState(sample_rnd_seed + warp_rnd_shift)
            warp_params = imagelib.gen_warp_params(
                self.resolution,
                self.sample_process_options.random_flip,
                rotation_range=self.sample_process_options.rotation_range,
                scale_range=self.sample_process_options.scale_range,
                tx_range=self.sample_process_options.tx_range,
                ty_range=self.sample_process_options.ty_range,
                rnd_state=rnd_state,
                warp_rnd_state=warp_rnd_state,
            )

        # 色彩迁移 (ct_mode) —— 使用配对图像作为参考
        ct_mode = opts.get('ct_mode', None)
        if ct_mode is not None and paired_img is not None:
            # paired_img 是 uint8 格式，转 float32 [0,1]
            ct_ref = np.multiply(paired_img, 1.0/255.0, dtype=np.float32)
            ct_resized = cv2.resize(
                ct_ref, (self.resolution, self.resolution),
                interpolation=cv2.INTER_LINEAR,
            )
            img = imagelib.color_transfer(ct_mode, img, ct_resized)

        # 随机 HSV 偏移
        hsv_amount = opts.get('random_hsv_shift_amount', 0)
        if hsv_amount != 0:
            # 均匀 HSV 偏移 + 随机渐变色彩（彩红/单色/多色，方向与纹理随机）
            img = imagelib.apply_random_hsv_shift_gradient(img, hsv_amount, rnd_state=rnd_state)

        # 随机偏色（定义重建目标的 C；输入项与目标项用同一 seed，结果一致）
        _cc = opts.get('random_color_cast', 0.0)
        if _cc:
            img = imagelib.apply_random_color_cast(img, _cc, seed=sample_rnd_seed)

        # 扭曲之前的随机增强（固定顺序：先噪点，再遮挡）；与 random_warp 相互独立
        img = imagelib.apply_pre_warp_augmentations(
            img,
            do_noise=opts.get('random_noise', False),
            do_occlusion=opts.get('random_occlusion', False),
            rnd_state=rnd_state,
        )

        # 弹性变形 / 随机变换 / 随机翻转
        border_replicate = opts.get('border_replicate', True)
        can_warp = opts.get('warp', False)
        can_transform = opts.get('transform', False)
        img = imagelib.warp_by_params(
            warp_params, img, can_warp, can_transform,
            can_flip=True, border_replicate=border_replicate,
            cv2_inter=cv2.INTER_LINEAR,
        )

        # ---- XSeg 独享数据增强 ----
        if self.xseg_augment:
            r = self.resolution
            # Face flare（mask 区域模糊）
            if xseg_mask is not None and np.random.randint(2) == 0:
                krn = np.random.randint(r // 4, r)
                krn = krn - krn % 2 + 1
                mask_resized = cv2.resize(xseg_mask, (r, r)) if xseg_mask.shape[:2] != (r, r) else xseg_mask
                if mask_resized.ndim == 3 and mask_resized.shape[2] > 1:
                    mask_resized = mask_resized[..., :1]
                img = img + cv2.GaussianBlur(img * mask_resized, (krn, krn), 0)
            # BG flare（背景区域模糊）
            if xseg_mask is not None and np.random.randint(2) == 0:
                krn = np.random.randint(r // 4, r)
                krn = krn - krn % 2 + 1
                mask_resized = cv2.resize(xseg_mask, (r, r)) if xseg_mask.shape[:2] != (r, r) else xseg_mask
                if mask_resized.ndim == 3 and mask_resized.shape[2] > 1:
                    mask_resized = mask_resized[..., :1]
                img = img + cv2.GaussianBlur(img * (1.0 - mask_resized), (krn, krn), 0)
            if np.random.randint(2) == 0:
                img = imagelib.apply_random_hsv_shift(img)
            else:
                img = imagelib.apply_random_rgb_levels(img)
            if np.random.randint(2) == 0:
                img = imagelib.apply_random_sharpen(img, 25, 5)
            else:
                img = imagelib.apply_random_motion_blur(img, 25, 5)
                img = imagelib.apply_random_gaussian_blur(img, 25, 5)
            if np.random.randint(2) == 0:
                img = imagelib.apply_random_nearest_resize(img, 25, 75)
            else:
                img = imagelib.apply_random_bilinear_resize(img, 25, 75)
            img = np.clip(img, 0, 1)
            img = imagelib.apply_random_jpeg_compress(img, 25)

        # 通道转换
        channel_type = opts.get('channel_type', SPCT.BGR)
        if channel_type == SPCT.BGR:
            out = img
        elif channel_type == SPCT.G:
            out = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)[..., None]
        elif channel_type == SPCT.GGG:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            out = np.repeat(gray[..., None], 3, -1)
        else:
            out = img

        # Nearest-resize 增强（压缩伪影模拟）
        nearest_to = opts.get('nearest_resize_to', None)
        if nearest_to is not None:
            out = cv2.resize(out, (nearest_to, nearest_to),
                             interpolation=cv2.INTER_NEAREST)

        # 归一化
        np.clip(out, 0, 1, out=out)
        if opts.get('normalize_tanh', False) and not self.debug:
            np.subtract(np.multiply(out, 2.0, out=out), 1.0, out=out)

        # 数据格式
        if opts.get('data_format', 'NHWC') == 'NCHW':
            out = np.transpose(out, (2, 0, 1))

        return out

    # ------------------------------------------------------------------
    # FACE_MASK 处理
    # ------------------------------------------------------------------

    def _process_face_mask(self, item, opts, sample_rnd_seed,
                            precomputed_warp_params=None,
                            precomputed_hull_mask=None):
        """处理 FACE_MASK 类型：生成掩码 → warp/flip → 归一化。

        优先使用 item 中 XSeg 遮罩（如存在），否则回退到特征点凸包。
        """
        SPFMT = SampleProcessor.FaceMaskType

        xseg_mask = item.get('xseg_mask')
        if xseg_mask is not None:
            # 确保缩放到 self.resolution
            oh, ow = xseg_mask.shape[:2]
            if oh != self.resolution or ow != self.resolution:
                xseg_mask = cv2.resize(xseg_mask, (self.resolution, self.resolution),
                                        interpolation=cv2.INTER_LINEAR)

        landmarks = item.get('landmarks')
        orig_shape = item.get('original_shape')
        oh, ow = orig_shape if orig_shape else (self.resolution, self.resolution)

        # 将 landmarks 缩放到分辨率空间
        lm_res = self._scale_landmarks(landmarks, oh, ow, self.resolution) if landmarks is not None else None

        shape_1c = (self.resolution, self.resolution, 1)
        face_mask_type = opts.get('face_mask_type', SPFMT.NONE)

        if face_mask_type == SPFMT.FULL_FACE:
            if xseg_mask is not None:
                mask = xseg_mask  # use XSeg directly
            elif precomputed_hull_mask is not None:
                mask = precomputed_hull_mask
            elif lm_res is not None:
                mask = LandmarksProcessor.get_image_hull_mask(shape_1c, lm_res)
            else:
                mask = np.zeros(shape_1c, dtype=np.float32)
        elif face_mask_type == SPFMT.EYES:
            if lm_res is not None:
                mask = LandmarksProcessor.get_image_eye_mask(shape_1c, lm_res)
            else:
                mask = np.zeros(shape_1c, dtype=np.float32)
        elif face_mask_type == SPFMT.EYES_MOUTH:
            base_mask = xseg_mask  # use XSeg as base if available
            if base_mask is None:
                if precomputed_hull_mask is not None:
                    base_mask = precomputed_hull_mask
                elif lm_res is not None:
                    base_mask = LandmarksProcessor.get_image_hull_mask(shape_1c, lm_res)
                else:
                    base_mask = np.zeros(shape_1c, dtype=np.float32)
            # 确保 3D (H, W, 1)，避免 em * base_mask 广播错误（2D × 3D → (H, W, H)）
            if base_mask.ndim == 2:
                base_mask = base_mask[..., None]
            if lm_res is not None:
                base_mask = base_mask.copy()
                if base_mask.max() != 0.0:
                    base_mask[base_mask != 0.0] = 1.0
                em = LandmarksProcessor.get_image_eye_mask(shape_1c, lm_res)
                em += LandmarksProcessor.get_image_mouth_mask(shape_1c, lm_res)
                em = np.clip(em, 0, 1)
                mask = em * base_mask
            else:
                mask = np.zeros(shape_1c, dtype=np.float32)
        else:
            mask = np.zeros(shape_1c, dtype=np.float32)

        # 随机参数（与同一样本的 FACE_IMAGE 用不同的 rnd_seed_shift 时保证独立性）
        rnd_shift = opts.get('rnd_seed_shift', 0)
        warp_rnd_shift = opts.get('warp_rnd_seed_shift', rnd_shift)

        # 使用预计算的 warp_params
        if precomputed_warp_params is not None:
            warp_params = precomputed_warp_params
        else:
            rnd_state = np.random.RandomState(sample_rnd_seed + rnd_shift)
            warp_rnd_state = np.random.RandomState(sample_rnd_seed + warp_rnd_shift)
            warp_params = imagelib.gen_warp_params(
                self.resolution,
                self.sample_process_options.random_flip,
                rotation_range=self.sample_process_options.rotation_range,
                scale_range=self.sample_process_options.scale_range,
                tx_range=self.sample_process_options.tx_range,
                ty_range=self.sample_process_options.ty_range,
                rnd_state=rnd_state,
                warp_rnd_state=warp_rnd_state,
            )

        # 变形 / 变换 / 翻转
        border_replicate = opts.get('border_replicate', False)
        can_warp = opts.get('warp', False)
        can_transform = opts.get('transform', False)
        mask = imagelib.warp_by_params(
            warp_params, mask, can_warp, can_transform,
            can_flip=True, border_replicate=border_replicate,
            cv2_inter=cv2.INTER_LINEAR,
        )

        # EYES_MOUTH 后归一化（warp 后插值衰减）
        if face_mask_type == SPFMT.EYES_MOUTH:
            div = mask.max()
            if div != 0.0:
                mask /= div

        if len(mask.shape) == 2:
            mask = mask[..., None]

        out = mask.astype(np.float32)

        if opts.get('data_format', 'NHWC') == 'NCHW':
            out = np.transpose(out, (2, 0, 1))

        return out

    # ------------------------------------------------------------------
    # 辅助方法
    # ------------------------------------------------------------------

    @staticmethod
    def _scale_landmarks(landmarks, orig_h, orig_w, resolution):
        """将 landmarks 从原始图像坐标空间缩放到分辨率空间。"""
        if landmarks is None:
            return None
        scaled = landmarks.copy().astype(np.float32)
        scaled[:, 0] *= resolution / orig_w
        scaled[:, 1] *= resolution / orig_h
        return scaled

    def _compute_hull_mask(self, item):
        """预计算 hull mask（供 FULL_FACE 和 EYES_MOUTH 复用）。

        优先使用 XSeg 遮罩（如存在），否则计算特征点凸包。
        始终保证输出尺寸为 (self.resolution, self.resolution, 1)。
        """
        xseg_mask = item.get('xseg_mask')
        if xseg_mask is not None:
            # 确保缩放到 self.resolution
            oh, ow = xseg_mask.shape[:2]
            if oh != self.resolution or ow != self.resolution:
                xseg_mask = cv2.resize(xseg_mask, (self.resolution, self.resolution),
                                        interpolation=cv2.INTER_LINEAR)
            if xseg_mask.dtype != np.float32:
                xseg_mask = xseg_mask.astype(np.float32)
            if xseg_mask.ndim == 2:
                xseg_mask = xseg_mask[..., None]
            return xseg_mask

        landmarks = item.get('landmarks')
        if landmarks is None:
            return None
        orig_shape = item.get('original_shape')
        oh, ow = orig_shape if orig_shape else (self.resolution, self.resolution)
        lm_res = self._scale_landmarks(landmarks, oh, ow, self.resolution)
        if lm_res is None:
            return None
        return LandmarksProcessor.get_image_hull_mask(
            (self.resolution, self.resolution, 1), lm_res)
