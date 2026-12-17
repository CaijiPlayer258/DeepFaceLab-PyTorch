# -*- coding: utf-8 -*-
"""
PIA: SimSwap 结构（官方 Generator_Adain_Upsample）+ 模型内可学习身份向量。

· 网络：SimSwap 原版 Generator（first_layer→down1..3→9×ResnetBlock_Adain→up3..1→last_layer），
  权重键名与官方 simswap_256.pth 一致，新模型首次运行会尝试灌入预训练权重；
· 身份：SimSwap 的 latent（ArcFace(source)）换成模型内可学习向量 id_src / id_dst；
  推理只喂 DST 一张图，不需要参考图；
· 没有 mask 输出（合成用 XSeg 等外部遮罩；predictor_func 只返回换好的脸）。
· 损失：L1 重建（src/dst 自身）+ 身份损失（ArcFace 1−cos）+ 循环一致（可选）。
"""

import multiprocessing
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from core.interact import interact as io
import core.leras          # noqa: F401
import core.leras.layers   # noqa: F401
from core.leras import nn
from facelib import FaceType
from models import ModelBase
from samplelib import SampleGeneratorFace, SampleProcessor

from .pia_net import (SimSwapGenerator, IDVector, IDAdapter, IDMatcher, ArcFaceTorch, load_simswap_state,
                      SimSwapDiscriminator, SimSwapPairs, SimSwapProjectedD)


class PIAModel(ModelBase):
    """PIA：SimSwap 结构 + 可学习身份向量（推理只喂一张 DST）。"""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault('force_model_class_name', 'PIA')
        super().__init__(*args, **kwargs)

    # ========== options ==========
    def on_initialize_options(self):
        device_config = nn.getCurrentDeviceConfig()
        lowest_vram = 2
        if len(device_config.devices) != 0:
            lowest_vram = device_config.devices.get_worst_device().total_mem_gb
        suggest_batch_size = 8 if lowest_vram >= 4 else 4

        self.options['resolution'] = self.load_or_def_option('resolution', 224)
        self.options['face_type'] = self.load_or_def_option('face_type', 'f')
        self.options['models_opt_on_gpu'] = self.load_or_def_option('models_opt_on_gpu', True)
        self.options['random_warp'] = self.load_or_def_option('random_warp', True)
        self.options['random_hsv_power'] = self.load_or_def_option('random_hsv_power', 0.0)
        self.options['clipgrad'] = self.load_or_def_option('clipgrad', False)
        self.options['optimizer'] = self.load_or_def_option('optimizer', 'adabelief')
        self.options['lr'] = self.load_or_def_option('lr', 5e-5)
        self.options['lr_dropout'] = self.load_or_def_option('lr_dropout', 'n')
        self.options['use_bf16'] = self.load_or_def_option('use_bf16', False)
        self.options['uniform_yaw'] = self.load_or_def_option('uniform_yaw', False)
        self.options['use_fast_generator'] = self.load_or_def_option('use_fast_generator', False)
        self.options['ct_mode'] = self.load_or_def_option('ct_mode', 'none')
        self.options['pretrain'] = self.load_or_def_option('pretrain', False)
        # PIA（SimSwap 结构）专属
        self.options['pia_id_dim'] = self.load_or_def_option('pia_id_dim', 512)
        self.options['pia_id_blocks'] = self.load_or_def_option('pia_id_blocks', 9)
        self.options['pia_id_power'] = self.load_or_def_option('pia_id_power', 10.0)
        self.options['pia_recon_power'] = self.load_or_def_option('pia_recon_power', 10.0)
        self.options['pia_cycle_power'] = self.load_or_def_option('pia_cycle_power', 0.0)
        self.options['pia_train_generator'] = self.load_or_def_option('pia_train_generator', True)

        ask_override = self.ask_override()
        _interactive = not self.silent_start
        if (self.is_first_run() or ask_override) and _interactive:
            self.ask_write_preview_history()
            self.ask_target_iter()
            self.ask_random_src_flip()
            self.ask_batch_size(suggest_batch_size)
            self.ask_backup_interval()
            self.ask_max_backups()

    # ========== initialization ==========
    def on_initialize(self):
        device_config = nn.getCurrentDeviceConfig()
        self.model_data_format = 'NCHW'
        nn.initialize(device_config, data_format=self.model_data_format)
        self.device = nn.device
        self.resolution = int(self.options['resolution'])
        self.face_type = {'h': FaceType.HALF, 'mf': FaceType.MID_FULL, 'f': FaceType.FULL,
                          'wf': FaceType.WHOLE_FACE, 'head': FaceType.HEAD}[
            str(self.options['face_type']).lower()]
        self.pretrain = bool(self.options.get('pretrain', False))
        self._arcface = None
        self._arcface_tried = False
        _ct = str(self.options.get('ct_mode', 'none') or 'none').strip().lower()
        self.ct_mode = None if _ct in ('none', '') else _ct

        # ---- 网络：SimSwap Generator + 两个可学习身份向量 ----
        _id_dim = int(self.options.get('pia_id_dim', 512) or 512)
        _n_blocks = int(self.options.get('pia_id_blocks', 9) or 9)
        self.generator = SimSwapGenerator(input_nc=3, output_nc=3, latent_size=_id_dim,
                                          n_blocks=_n_blocks, deep=False)
        self.id_src = IDVector(_id_dim, name='id_src')
        self.id_dst = IDVector(_id_dim, name='id_dst')
        # dst 条件化身份映射：latent = normalize(id_src + MLP(ArcFace(dst)))
        self.id_mlp = IDAdapter(_id_dim, hidden=_id_dim, name='id_mlp')
        # dst 条件化模板匹配器：e_dst → 64 个 haixiu7 身份模板的加权 → latent
        self.id_matcher = IDMatcher(_id_dim, n_templates=64, name='id_matcher')
        for _m in (self.generator, self.id_src, self.id_dst, self.id_mlp, self.id_matcher):
            _m.to(self.device)
        try:
            _tp = Path(str(self.training_data_src_path)).parent / (Path(str(self.training_data_src_path)).name + '_templates.npz')
            if _tp.is_file():
                _arr = np.load(str(_tp))['templates']
                with torch.no_grad():
                    self.id_matcher.templates.copy_(torch.from_numpy(_arr).float().to(self.device))
                io.log_info('[PIA] 模板库已载入：%d 个模板（%s）' % (_arr.shape[0], _tp.name))
        except Exception as _e:
            io.log_info('[PIA] 模板库加载失败：%s' % _e)

        self.model_filename_list = [
            [self.generator, 'generator.pth'],
            [self.id_src, 'id_src.pth'],
            [self.id_dst, 'id_dst.pth'],
            [self.id_mlp, 'id_mlp.pth'],
            [self.id_matcher, 'id_matcher.pth'],
        ]

        # ---- 优化器 ----
        if self.is_training:
            _opt_name = str(self.options.get('optimizer', 'adabelief')).lower()
            _opt_map = {'adam': nn.Adam, 'adabelief': nn.AdaBelief, 'lion': nn.Lion}
            _opt_class = _opt_map.get(_opt_name, nn.AdaBelief)
            if self.pretrain:
                # 预训练 = SimSwap 配方：只有生成器，Adam beta1=0.5（官方 train.py 同款）
                _opt_class = nn.Adam
                _trainable = list(self.generator.get_weights())
            else:
                _trainable = (list(self.id_src.get_weights()) + list(self.id_dst.get_weights())
                              + list(self.id_matcher.get_weights()))
                _train_gen = bool(self.options.get('pia_train_generator', True))
                if _train_gen:
                    _trainable = _trainable + list(self.generator.get_weights())
                else:
                    for _p in self.generator.parameters():
                        _p.requires_grad_(False)
            _clipnorm = 1.0 if bool(self.options.get('clipgrad', False)) else 0.0
            _lr = float(self.options.get('lr', 5e-5) or 5e-5)
            _lr_dropout = 0.3 if (str(self.options.get('lr_dropout', 'n')) in ('y', 'cpu')
                                  and not self.pretrain) else 1.0
            _opt_kw = dict(lr=_lr, name='src_dst_opt', lr_dropout=_lr_dropout, clipnorm=_clipnorm)
            if _opt_class is nn.Adam:
                _opt_kw['beta_1'] = 0.5 if self.pretrain else 0.9
            self.src_dst_opt = _opt_class(_trainable, **_opt_kw)
            self.model_filename_list += [[self.src_dst_opt, 'src_dst_opt.pth']]

            # ---- 预训练（SimSwap 配方）：判别器 D1/D2 + 同身份配对取样器 ----
            self._ss_pairs = None
            if self.pretrain:
                _pt_dir = Path(str(self.get_pretraining_data_path() or self.training_data_dst_path))
                if _pt_dir.suffix.lower() == '.pak':
                    _pt_dir = _pt_dir.parent
                _nn = _pt_dir.parent / (_pt_dir.name + '_nn.npz')
                if not _nn.is_file():
                    raise RuntimeError(
                        'PIA 预训练缺同身份近邻表 %s —— 先跑 python app/tools/pia_identities.py %s'
                        % (_nn, _pt_dir))
                self._ss_pairs = SimSwapPairs(str(_pt_dir), str(_nn),
                                              resolution=self.resolution,
                                              batch_size=self.get_batch_size())
                # SimSwap train.py 的判别器：ProjectedDiscriminator（pg_modules）
                self.netD = SimSwapProjectedD(diffaug=False, interp224=False).to(self.device)
                self._ss_step = 0
                self.d_opt = nn.Adam(self.netD.get_trainable(), lr=_lr, name='d_opt',
                                     beta_1=0.5, beta_2=0.99)
                self.model_filename_list += [[self.netD, 'netD.pth'],
                                             [self.d_opt, 'd_opt.pth']]

            # ---- 数据生成器（与旧 PIA 同一套样本规格；mask 样本只为了生成器兼容，损失不用）----
            cpu_count = min(multiprocessing.cpu_count(), 8)
            generators_count = max(1, cpu_count // 2)
            # PIA 的数据管线对照 SimSwap：官方 data_loader_Swapping 只有 ToTensor，
            # 没有任何几何 / 色彩增强（没有 warp、旋转缩放平移、翻转、HSV、色彩迁移）。
            # 所以这里单开一套：全部关掉（模型靠 AdaIN 注入身份，几何由输入给，
            # 再 warp 会把要学的几何搞乱）。数据只用现成的对齐脸。
            _opts = SampleProcessor.Options(
                rotation_range=[0, 0], scale_range=[0, 0],
                tx_range=[0, 0], ty_range=[0, 0],
                random_flip=False,
            )
            _out = [
                {'sample_type': SampleProcessor.SampleType.FACE_IMAGE,
                 'warp': False, 'ct_mode': None, 'transform': True,
                 'channel_type': SampleProcessor.ChannelType.BGR,
                 'face_type': self.face_type, 'data_format': nn.data_format,
                 'resolution': self.resolution},
                {'sample_type': SampleProcessor.SampleType.FACE_IMAGE,
                 'warp': False, 'transform': True,
                 'channel_type': SampleProcessor.ChannelType.BGR,
                 'face_type': self.face_type, 'data_format': nn.data_format,
                 'resolution': self.resolution},
                {'sample_type': SampleProcessor.SampleType.FACE_MASK,
                 'warp': False, 'transform': True,
                 'channel_type': SampleProcessor.ChannelType.G,
                 'face_mask_type': SampleProcessor.FaceMaskType.FULL_FACE,
                 'face_type': self.face_type, 'data_format': nn.data_format,
                 'resolution': self.resolution},
                {'sample_type': SampleProcessor.SampleType.FACE_MASK,
                 'warp': False, 'transform': True,
                 'channel_type': SampleProcessor.ChannelType.G,
                 'face_mask_type': SampleProcessor.FaceMaskType.EYES_MOUTH,
                 'face_type': self.face_type, 'data_format': nn.data_format,
                 'resolution': self.resolution},
            ]
            _src_path = self.training_data_src_path
            _dst_path = self.training_data_dst_path
            if self.pretrain:
                # 预训练：src / dst 都用预训练集（多身份人脸集），与 SAEHD 同义
                _pt = self.get_pretraining_data_path() or self.training_data_dst_path
                _pt = Path(str(_pt))
                if _pt.suffix.lower() == '.pak':
                    _pt = _pt.parent
                _src_path = _dst_path = str(_pt)
            _gen_src = SampleGeneratorFace(
                _src_path, debug=self.is_debug(), batch_size=self.get_batch_size(),
                sample_process_options=_opts, output_sample_types=_out,
                generators_count=generators_count,
                uniform_yaw_distribution=bool(self.options.get('uniform_yaw', False)))
            _gen_dst = SampleGeneratorFace(
                _dst_path, debug=self.is_debug(), batch_size=self.get_batch_size(),
                sample_process_options=_opts,
                output_sample_types=_out, generators_count=generators_count)
            self.set_training_data_generators([_gen_src, _gen_dst])

        # ---- 权重：已有存档就读档；没有 generator.pth 才灌 SimSwap 预训练 ----
        # 注意：不能靠 is_first_run()（那是 iter==0）—— 界面 /api/models/create 建的
        # dat 是 iter=1，is_first_run() 恒 False，预训练就永远加载不上（踩过）。
        _has_gen = Path(self.get_strpath_storage_for_file('generator.pth')).is_file()
        _has_ids = (Path(self.get_strpath_storage_for_file('id_src.pth')).is_file()
                    and Path(self.get_strpath_storage_for_file('id_dst.pth')).is_file())
        for _model, _fn in self.model_filename_list:
            if not self.is_first_run():
                _model.load_weights(str(Path(self.get_strpath_storage_for_file(_fn))))
            else:
                _model.init_weights()
        if not _has_gen:
            self._try_load_simswap_pretrained()
        if (not self.pretrain) and ((not _has_gen) or (not _has_ids)):
            self._init_id_vectors_from_data()

    def _try_load_simswap_pretrained(self):
        """首次运行：把 simswap_256.pth 灌进 generator（键名一致 → 直接 load）。"""
        try:
            import os
            cand = []
            _env = os.environ.get('DFL_SIMSWAP_CKPT')
            if _env:
                cand.append(Path(_env))
            for _b in Path(__file__).resolve().parents:
                cand.append(_b / 'weights' / 'simswap_256.pth')
                cand.append(_b / 'weights' / 'simswap' / 'simswap_256.pth')
                cand.append(_b / 'modelhub' / 'simswap' / 'simswap_256.pth')
            _p = next((c for c in cand if c.is_file()), None)
            if _p is None:
                io.log_info('[PIA] 没找到 simswap_256.pth —— generator 随机初始化（可放 weights/ 下）')
                return
            miss, unexp = load_simswap_state(self.generator, _p)
            io.log_info('[PIA] 已加载 SimSwap 预训练：%s（缺 %d / 多 %d）'
                        % (_p.name, len(miss), len(unexp)))
        except Exception as _e:                                   # noqa: BLE001
            io.log_info('[PIA] SimSwap 预训练加载失败：%s' % _e)

    def _init_id_vectors_from_data(self):
        """用数据集的 ArcFace 均值初始化 id_src / id_dst。

        预训练生成器（SimSwap）的 latent 是 ArcFace embedding（L2 归一化）——
        随机 N(0,0.01) 的向量喂进去出来的是一团噪声（实测预览就是这样）。
        所以首次运行拿数据集里若干张图的 embedding 取平均当起点。
        """
        try:
            arc = self._get_arcface()
            if arc is None:
                return
            import glob as _glob
            import cv2 as _cv2

            def _mean_emb(path):
                if not path:
                    return None
                from pathlib import Path as _P
                p = str(path)
                imgs = []
                _samples = None
                try:
                    _pp = _P(p)
                    if _pp.is_dir() and (_pp / 'faceset.pak').is_file():
                        from samplelib.PackedFaceset import PackedFaceset
                        _samples = PackedFaceset.load(_pp)
                    elif p.lower().endswith('.pak'):
                        from samplelib.PackedFaceset import PackedFaceset
                        _samples = PackedFaceset.load(_P(p).parent)
                    if _samples:
                        import numpy as _np
                        for s in _samples[:64]:
                            try:
                                raw = s.read_raw_file()
                                img = _cv2.imdecode(_np.frombuffer(raw, _np.uint8), _cv2.IMREAD_COLOR)
                                if img is not None:
                                    imgs.append(img)
                            except Exception:
                                pass
                    if not imgs:
                        for f in sorted(_glob.glob(p + '/*.jpg'))[:64]:
                            img = _cv2.imread(f)
                            if img is not None:
                                imgs.append(img)
                except Exception:
                    pass
                if not imgs:
                    return None
                vecs = []
                with torch.no_grad():
                    for i in range(0, len(imgs), 16):
                        batch = imgs[i:i + 16]
                        xs = []
                        for im in batch:
                            im = _cv2.resize(im, (224, 224), interpolation=_cv2.INTER_LINEAR)
                            xs.append((im.astype('float32') / 255.0).transpose(2, 0, 1))
                        x = torch.from_numpy(np.stack(xs)).float().to(self.device)
                        vecs.append(arc.embed(x).cpu())
                e = torch.cat(vecs, 0).mean(0)
                e = e / (e.norm() + 1e-8)
                return e

            e_src = _mean_emb(self.training_data_src_path)
            e_dst = _mean_emb(self.training_data_dst_path)
            with torch.no_grad():
                if e_src is not None:
                    self.id_src.v.data.copy_(e_src.to(self.device))
                if e_dst is not None:
                    self.id_dst.v.data.copy_(e_dst.to(self.device))
            io.log_info('[PIA] 身份向量初始化：src %s / dst %s'
                        % ('ArcFace均值' if e_src is not None else '随机',
                           'ArcFace均值' if e_dst is not None else '随机'))
        except Exception as _e:
            io.log_info('[PIA] 身份向量初始化失败（保持随机）：%s' % _e)

    def get_model_filename_list(self):
        return self.model_filename_list

    def onSave(self):
        for model, filename in self.model_filename_list:
            model.save_weights(self.get_strpath_storage_for_file(filename))

    # ========== forward ==========
    def _gen(self, x, v):
        """DFL 的图是 BGR、[0,1]；SimSwap 的预训练生成器吃 RGB、[0,1]。

        两处都在这里转：x 翻成 RGB 进生成器，出来再翻回 BGR（损失/预览/合成都是 BGR）。
        不转的话颜色通道换掉，预训练权重的行为直接歪掉。
        """
        y = self.generator(x[:, [2, 1, 0], :, :], v)
        return y[:, [2, 1, 0], :, :]

    def _arc_latent(self, x):
        """预训练时的身份向量：ArcFace(输入图) 现算（SimSwap 训练同款，多身份通用）。"""
        arc = self._get_arcface()
        if arc is None:
            raise RuntimeError('[PIA] 预训练需要 ArcFace（weights/arcface_mbf.onnx）')
        with torch.no_grad():
            return arc.embed(x).detach()

    def _adapted_latent(self, warped_dst):
        """dst 条件化的 src 身份向量：ArcFace(dst) → 模板匹配器 → latent。"""
        arc = self._get_arcface()
        if arc is None:
            return self.id_src()
        with torch.no_grad():
            e_dst = arc.embed(warped_dst)
        return self.id_matcher(e_dst)

    def _forward(self, warped_src, warped_dst=None):
        if self.pretrain:
            v_src = self._arc_latent(warped_src)
            v_dst = self._arc_latent(warped_dst) if warped_dst is not None else None
            out = {'pred_src_src': self._gen(warped_src, v_src)}
            if warped_dst is not None:
                out['pred_dst_dst'] = self._gen(warped_dst, v_dst)
                out['pred_swap'] = self._gen(warped_dst, v_src)
            return out
        # 正式训练：src / dst 两侧都走模板匹配器（同一个 matcher，输入端是各自的 ArcFace）
        _ls = self._adapted_latent(warped_src)
        out = {'pred_src_src': self._gen(warped_src, _ls), 'src_latent': _ls}
        if warped_dst is not None:
            out['pred_dst_dst'] = self._gen(warped_dst, self.id_dst())
            _lat = self._adapted_latent(warped_dst)
            out['pred_swap'] = self._gen(warped_dst, _lat)
            out['swap_latent'] = _lat
        return out

    def _cycle_loss(self, target_src, target_dst, weight=1.0):
        v_src = self.id_src()
        v_dst = self.id_dst()
        with torch.no_grad():
            f = self._gen(target_dst, v_src)
            g = self._gen(target_src, v_dst)
        back_d = self._gen(f, v_dst)
        back_s = self._gen(g, v_src)
        return (F.l1_loss(back_d, target_dst) + F.l1_loss(back_s, target_src)) * weight

    def _get_arcface(self):
        """懒加载冻结的 ArcFace（arcface_mbf.onnx → torch），用于身份损失。"""
        if self._arcface is not None:
            return self._arcface
        if self._arcface_tried:
            return None
        self._arcface_tried = True
        try:
            import os as _os
            from pathlib import Path as _Path
            cands = []
            _env = _os.environ.get('DFL_WEIGHTS_DIR')
            if _env:
                cands.append(_Path(_env) / 'arcface_mbf.onnx')
            for _b in _Path(__file__).resolve().parents:
                cands.append(_b / 'weights' / 'arcface_mbf.onnx')
                cands.append(_b / 'modelhub' / 'onnx' / 'ArcFace' / 'arcface_mbf.onnx')
            _p = next((c for c in cands if c.is_file()), None)
            if _p is None:
                io.log_info('[PIA] 找不到 arcface_mbf.onnx，身份损失跳过')
                return None
            self._arcface = ArcFaceTorch(str(_p)).to(self.device)
            io.log_info('[PIA] 身份损失使用 ArcFace：%s' % _p.name)
            return self._arcface
        except Exception as _e:                                  # noqa: BLE001
            io.log_info('[PIA] ArcFace 加载失败，身份损失跳过：%s' % _e)
            return None

    @staticmethod
    def _id_cos(e_pred, e_ref):
        """SimSwap 的 L_Id：1 − cos(v_R, v_S)，输入都已 L2 归一化。"""
        return (1.0 - (e_pred * e_ref).sum(dim=1)).mean()

    def tensor_from_np(self, x):
        if isinstance(x, torch.Tensor):
            return x
        return torch.from_numpy(x).float().to(self.device)

    def _ss_perm(self):
        import numpy as _np
        return _np.random.permutation(self.get_batch_size())

    def _ss_one_step(self):
        """SimSwap 的 train.py（projected_model）+ projected_discriminator 原样：

        一个 step 里两个 interval，各自取一个新的同身份 batch（src_image1 / src_image2）：
          interval 0（G）: img_fake = netG(src_image1, latent_id)
              loss_G = -netD(img_fake, None)[0].mean()
                       + ID (1 - cos(arc(interp112(fake)), latent_id)) * 20
                       + feat (L1(netD(img_fake)[1]['3'], netD.get_feature(src_image1)['3'])) * 10
                       + Rec (L1(fake, src_image1)) * 10   ← 只有偶数 step
          interval 1（D）: hinge
              loss_D = relu(1 + D(G(src_image1, latent).detach())) + relu(1 - D(src_image2))
          奇数 step 用 src_image2 打乱后的行当 img_id（train.py 的 randindex）。
        latent_id = F.normalize(netArc(interp112(img_id, bicubic)))。
        """
        arc = self._get_arcface()

        # ---------------- interval 0: G ----------------
        s1_np, s2_np = self._ss_pairs.next_batch()
        id_np = s2_np if (self._ss_step % 2 == 0) else s2_np[self._ss_perm()]
        img_att = torch.from_numpy(s1_np).float().to(self.device)
        img_id = torch.from_numpy(id_np).float().to(self.device)
        with torch.no_grad():
            latent_id = arc.embed(img_id, 'bicubic')
        fake = self._gen(img_att, latent_id)
        gen_logits, feat = self.netD(fake, None)
        loss_Gmain = (-gen_logits).mean()
        latent_fake = arc.embed(fake, 'bicubic')
        loss_G_ID = (1.0 - (latent_fake * latent_id).sum(dim=1)).mean()
        with torch.no_grad():
            real_feat = self.netD.get_feature(img_att)
        loss_feat = F.l1_loss(feat["3"], real_feat["3"])
        loss_g = loss_Gmain + loss_G_ID * 20.0 + loss_feat * 10.0
        if self._ss_step % 2 == 0:
            loss_g = loss_g + F.l1_loss(fake, img_att) * 10.0
        self.src_dst_opt.zero_grad()
        loss_g.backward()
        self.src_dst_opt.step()

        # ---------------- interval 1: D ----------------
        d1_np, d2_np = self._ss_pairs.next_batch()
        d_id_np = d2_np if (self._ss_step % 2 == 0) else d2_np[self._ss_perm()]
        d_att = torch.from_numpy(d1_np).float().to(self.device)
        d_id = torch.from_numpy(d_id_np).float().to(self.device)
        with torch.no_grad():
            d_lat = arc.embed(d_id, 'bicubic')
            d_fake = self._gen(d_att, d_lat)
        gen_logits_d, _ = self.netD(d_fake, None)
        loss_Dgen = F.relu(torch.ones_like(gen_logits_d) + gen_logits_d).mean()
        real_logits, _ = self.netD(d_id, None)
        loss_Dreal = F.relu(torch.ones_like(real_logits) - real_logits).mean()
        loss_d = loss_Dgen + loss_Dreal
        self.d_opt.zero_grad()
        loss_d.backward()
        self.d_opt.step()

        self._ss_step += 1
        return (float((loss_g + loss_d).item()), float(loss_g.item()), float(loss_d.item()))

    def train_one_step(self, warped_src, target_src, warped_dst=None, target_dst=None):
        if self.pretrain and getattr(self, '_ss_pairs', None) is not None:
            return self._ss_one_step()
        ws = self.tensor_from_np(warped_src)
        ts = self.tensor_from_np(target_src)
        wd = self.tensor_from_np(warped_dst) if warped_dst is not None else None
        td = self.tensor_from_np(target_dst) if target_dst is not None else None

        fw = self._forward(ws, wd)

        # 日志 / 状态栏要两个损失（[src_loss][dst_loss]）：前端 ITER_RE 是按两项解析的，
        # 只回一项的话 iter 永远显示 0。这里 src_loss = 重建项，dst_loss = 身份 + 循环项。
        loss_src = 0.0
        loss_dst = 0.0
        _rp = float(self.options.get('pia_recon_power', 10.0) or 0.0)
        if _rp > 0.0:
            loss_src = loss_src + _rp * F.l1_loss(fw['pred_src_src'], ts)
            if td is not None and 'pred_dst_dst' in fw:
                loss_dst = loss_dst + _rp * F.l1_loss(fw['pred_dst_dst'], td)

        _id_p = float(self.options.get('pia_id_power', 10.0) or 0.0)
        if _id_p > 0.0 and 'pred_src_src' in fw:
            _arc = self._get_arcface()
            if _arc is not None:
                # SS 也要和自己匹配：matcher 对 src 出的 latent，生成器重建出来的身份得对得上
                _e_t = _arc.embed(ts)
                _e_ss = _arc.embed(fw['pred_src_src'])
                loss_src = loss_src + _id_p * (1.0 - (_e_ss * _e_t).sum(dim=1)).mean()
        if _id_p > 0.0 and 'pred_swap' in fw:
            _arc = self._get_arcface()
            if _arc is not None:
                # 身份损失只作用在换脸输出上；目标是这一批 src 目标里最合适（同角度）的那张：
                # 侧脸和正脸的 ArcFace 差别很大（实测桶中心余弦只有 0.74~0.78），
                # 不能硬拉到随机那张 src 上——每个 dst 样本取 batch 内相似度最大的 src 目标。
                # 模板匹配器选了哪个（加权）模板当身份目标，换脸输出就得像它
                _tgt = fw['swap_latent'].detach()
                _e_sw = _arc.embed(fw['pred_swap'])           # [B,512] 归一化
                _lid = (1.0 - (_e_sw * _tgt).sum(dim=1)).mean()
                loss_dst = loss_dst + _id_p * _lid

        _cyc_p = float(self.options.get('pia_cycle_power', 0.0) or 0.0)
        if _cyc_p > 0.0 and td is not None:
            loss_dst = loss_dst + self._cycle_loss(ts, td, weight=_cyc_p)

        loss = loss_src + loss_dst
        self.src_dst_opt.zero_grad()
        loss.backward()
        self.src_dst_opt.step()
        def _f(x):
            try:
                return float(x.item())
            except Exception:
                return float(x)
        return _f(loss), _f(loss_src), _f(loss_dst)

    def onTrainOneIter(self):
        samples = self.generate_next_samples()
        ws, ts = samples[0][0], samples[0][1]
        wd = samples[1][0] if len(samples) > 1 and len(samples[1]) > 0 else None
        td = samples[1][1] if wd is not None and len(samples[1]) > 1 else None
        loss, loss_src, loss_dst = self.train_one_step(ws, ts, wd, td)
        return (('src_loss', loss_src), ('dst_loss', loss_dst))

    # ========== preview / merge ==========
    def onGetPreview(self, samples, for_history=False):
        if self.pretrain and getattr(self, '_ss_pairs', None) is not None:
            # 预训练预览（SimSwap 配方）：[几何输入 img_att | 换身份结果 | 身份来源 img_id | img_id 重建]
            att_np, id_np = self._ss_pairs.next_batch()
            att = torch.from_numpy(att_np).float().to(self.device)
            idv = torch.from_numpy(id_np).float().to(self.device)
            with torch.no_grad():
                lat = self._get_arcface().embed(idv)
                fake = self._gen(att, lat)
                fake2 = self._gen(idv, lat)
            A = np.clip(nn.to_data_format(att_np, 'NHWC', self.model_data_format), 0.0, 1.0)
            I = np.clip(nn.to_data_format(id_np, 'NHWC', self.model_data_format), 0.0, 1.0)
            FA = np.clip(nn.to_data_format(fake.cpu().float().numpy(), 'NHWC', self.model_data_format), 0.0, 1.0)
            FI = np.clip(nn.to_data_format(fake2.cpu().float().numpy(), 'NHWC', self.model_data_format), 0.0, 1.0)
            n = min(4, att_np.shape[0])
            st = [np.concatenate((A[i], FA[i], I[i], FI[i]), axis=1) for i in range(n)]
            return [('PIA pretrain preview', np.concatenate(st, axis=0))]
        (ws, ts) = samples[0][0], samples[0][1]
        (wd, td) = samples[1][0], samples[1][1]
        with torch.no_grad():
            fw = self._forward(self.tensor_from_np(ws), self.tensor_from_np(wd))
        S = np.clip(nn.to_data_format(ts, 'NHWC', self.model_data_format), 0.0, 1.0)
        D = np.clip(nn.to_data_format(td, 'NHWC', self.model_data_format), 0.0, 1.0)
        SS = np.clip(nn.to_data_format(fw['pred_src_src'].cpu().float().numpy(), 'NHWC',
                                       self.model_data_format), 0.0, 1.0)
        SW = np.clip(nn.to_data_format(fw['pred_swap'].cpu().float().numpy(), 'NHWC',
                                       self.model_data_format), 0.0, 1.0)
        n = min(4, ts.shape[0])
        st = []
        for i in range(n):
            st.append(np.concatenate((S[i], SS[i], SW[i], D[i]), axis=1))
        return [('PIA preview', np.concatenate(st, axis=0))]

    def predictor_func(self, face):
        """合成用：单张对齐脸（NHWC、BGR、0..1）→ dst 条件化 latent 换出的脸（NHWC）。"""
        face = nn.to_data_format(face[None, ...], self.model_data_format, 'NHWC')
        face_t = torch.from_numpy(np.ascontiguousarray(face)).float().to(self.device)
        with torch.no_grad():
            out = self._gen(face_t, self._adapted_latent(face_t))
        bgr = out.detach().cpu().numpy()
        return nn.to_data_format(bgr, 'NHWC', self.model_data_format)[0]

    def get_MergerConfig(self):
        import merger
        return (
            self.predictor_func,
            (self.resolution, self.resolution, 3),
            merger.MergerConfigMasked(face_type=self.face_type, default_mode='overlay'),
        )

    def export_dfm(self):
        """导出 ONNX：输入 NCHW 人脸，id_src 烘进图里，输出只有换好的脸（无 mask）。"""
        _out = Path(self.get_strpath_storage_for_file('model.dfm'))
        _v = self.id_src().detach().clone()

        class Wrapper(torch.nn.Module):
            def __init__(self, g, v):
                super().__init__()
                self.g = g
                self.v = v

            def forward(self, x):
                return self.g(x[:, [2, 1, 0], :, :], self.v)[:, [2, 1, 0], :, :]

        w = Wrapper(self.generator, _v).eval().to('cpu')
        dummy = torch.randn(1, 3, self.resolution, self.resolution).float()
        torch.onnx.export(w, dummy, str(_out),
                          input_names=['in_face:0'], output_names=['out_celeb_face:0'],
                          dynamic_axes={'in_face:0': {0: 'batch'}})
        io.log_info('Exported: %s' % _out)


Model = PIAModel
