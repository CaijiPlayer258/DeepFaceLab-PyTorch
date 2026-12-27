# -*- coding: utf-8 -*-
"""SAEHD 维度转换（Net2WiderNet）：改 e_dims / ae_dims / d_dims / d_mask_dims。

改维度会让权重形状变：直接改 dat 里的 options 再加载 -> 形状不符 -> 模块被随机重置
（那部分训练等于全丢）。这里按 Net2WiderNet（Chen et al. 2015）做「函数保持」的
加宽：新通道复制已有通道，下游对应输入权重除以副本份数（前向输出不变）；
缩窄是有损的 —— 按通道 L2 重要性挑要保留的那些。

支持：df 架构（df / df-ud / df-udt / df-d / df-dt ... 同一个名字表）
不支持：liae（inter_AB/inter_B 里 ae_out=2*ae 的组合还没建名字表）、lite 修饰符。

用法:
    python -m models.Model_SAEHD.resize_dims --model-dir <dir> --model-name DF-UD416WF \\
        --ae-dims 512 --e-dims 96 --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import resize_inter as ri

__all__ = [
    'DimsError', 'DimsPlan', 'infer_dims', 'plan_dims', 'apply_dims_plan',
    'resize_dims', 'main',
]

_BACKUP_TS_FMT = '%Y%m%d-%H%M%S'
_HISTORY_KEY = '_dim_history'
_HISTORY_MAX = 50
_DIM_KEYS = ('e_dims', 'ae_dims', 'd_dims', 'd_mask_dims')


class DimsError(Exception):
    """维度转换做不了（架构不支持 / 名字对不上 / 形状不符）时抛出。"""


# ────────────────────────────── .pth 读写（带 _names.json） ──────────────────────────────

def _load_pth(path: Path):
    """-> (params: List[np.ndarray], keys: List[str], meta: dict)"""
    if not path.is_file():
        raise DimsError('缺少权重文件: ' + str(path))
    try:
        with zipfile.ZipFile(path, 'r') as z:
            names = z.namelist()
            pkeys = sorted([n for n in names if n.startswith('param_') and n.endswith('.npy')],
                           key=lambda s: int(s[len('param_'):-4]))
            params = []
            for n in pkeys:
                with z.open(n) as fh:
                    params.append(np.load(fh))
            meta = None
            if '_names.json' in names:
                meta = json.loads(z.read('_names.json').decode('utf-8'))
    except DimsError:
        raise
    except Exception as e:                                          # noqa: BLE001
        raise DimsError(path.name + ' 读取失败（' + type(e).__name__ + ': ' + str(e) + '）')
    if not isinstance(meta, dict) or not meta.get('keys'):
        raise DimsError(path.name + ' 没有 _names.json（旧格式权重）—— 拿不到参数名，'
                                 '没法按名字做维度映射（先正常训练/保存一次生成新格式）')
    keys = [str(k) for k in meta.get('keys') or []]
    if len(keys) != len(params):
        raise DimsError(path.name + ' 的 _names.json keys(' + str(len(keys)) + ') 与参数个数('
                         + str(len(params)) + ') 不一致')
    return params, keys, meta


def _write_pth(path: Path, params: List[np.ndarray], meta: dict) -> None:
    tmp = path.parent / (path.name + '.tmp' + str(os.getpid()))
    try:
        with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_STORED) as z:
            for i, a in enumerate(params):
                import io as _io
                buf = _io.BytesIO()
                np.save(buf, np.ascontiguousarray(a))
                z.writestr('param_' + str(i) + '.npy', buf.getvalue())
            meta2 = dict(meta)
            meta2['shapes'] = [list(map(int, np.shape(a))) for a in params]
            z.writestr('_names.json', json.dumps(meta2, ensure_ascii=False).encode('utf-8'))
        os.replace(tmp, path)
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass


# ────────────────────────────── 名字表 -> (in, out) 空间 ──────────────────────────────
# 空间描述符: ('c',) 常量; ('s', name) 普通通道空间; ('u', name) upscale 的 4 倍分组输出

def _c():
    return ('c',)


def _s(n):
    return ('s', n)


def _u(n):
    return ('u', n)


def _encoder_specs(has_t: bool):
    if not has_t:
        return [
            ('down1#0', 'down1#1', _c(), _s('e1')),
            ('down1#2', 'down1#3', _s('e1'), _s('e2')),
            ('down1#4', 'down1#5', _s('e2'), _s('e4')),
            ('down1#6', 'down1#7', _s('e4'), _s('e8')),
        ]
    return [
        ('down1#0', 'down1#1', _c(), _s('e1')),
        ('res1#0', 'res1#1', _s('e1'), _s('e1')),
        ('res1#2', 'res1#3', _s('e1'), _s('e1')),
        ('down2#0', 'down2#1', _s('e1'), _s('e2')),
        ('down3#0', 'down3#1', _s('e2'), _s('e4')),
        ('down4#0', 'down4#1', _s('e4'), _s('e8')),
        ('down5#0', 'down5#1', _s('e8'), _s('e8')),
        ('res5#0', 'res5#1', _s('e8'), _s('e8')),
        ('res5#2', 'res5#3', _s('e8'), _s('e8')),
    ]


def _decoder_specs(has_t: bool):
    w = []
    if not has_t:
        w += [
            ('upscale0#0', 'upscale0#1', _s('aeo'), _u('d8')),
            ('upscale1#0', 'upscale1#1', _s('d8'), _u('d4')),
            ('upscale2#0', 'upscale2#1', _s('d4'), _u('d2')),
            ('res0#0', 'res0#1', _s('d8'), _s('d8')),
            ('res0#2', 'res0#3', _s('d8'), _s('d8')),
            ('res1#0', 'res1#1', _s('d4'), _s('d4')),
            ('res1#2', 'res1#3', _s('d4'), _s('d4')),
            ('res2#0', 'res2#1', _s('d2'), _s('d2')),
            ('res2#2', 'res2#3', _s('d2'), _s('d2')),
            ('upscalem0#0', 'upscalem0#1', _s('aeo'), _u('dm8')),
            ('upscalem1#0', 'upscalem1#1', _s('dm8'), _u('dm4')),
            ('upscalem2#0', 'upscalem2#1', _s('dm4'), _u('dm2')),
            ('upscalem3#0', 'upscalem3#1', _s('dm2'), _u('dm1')),
            ('out_conv#0', 'out_conv#1', _s('d2'), _c()),
            ('out_conv1#0', 'out_conv1#1', _s('d2'), _c()),
            ('out_conv2#0', 'out_conv2#1', _s('d2'), _c()),
            ('out_conv3#0', 'out_conv3#1', _s('d2'), _c()),
            ('out_convm#0', 'out_convm#1', _s('dm1'), _c()),
        ]
        return w
    w += [
        ('upscale0#0', 'upscale0#1', _s('aeo'), _u('d8')),
        ('upscale1#0', 'upscale1#1', _s('d8'), _u('d8')),
        ('upscale2#0', 'upscale2#1', _s('d8'), _u('d4')),
        ('upscale3#0', 'upscale3#1', _s('d4'), _u('d2')),
        ('res0#0', 'res0#1', _s('d8'), _s('d8')),
        ('res0#2', 'res0#3', _s('d8'), _s('d8')),
        ('res1#0', 'res1#1', _s('d8'), _s('d8')),
        ('res1#2', 'res1#3', _s('d8'), _s('d8')),
        ('res2#0', 'res2#1', _s('d4'), _s('d4')),
        ('res2#2', 'res2#3', _s('d4'), _s('d4')),
        ('res3#0', 'res3#1', _s('d2'), _s('d2')),
        ('res3#2', 'res3#3', _s('d2'), _s('d2')),
        ('upscalem0#0', 'upscalem0#1', _s('aeo'), _u('dm8')),
        ('upscalem1#0', 'upscalem1#1', _s('dm8'), _u('dm8')),
        ('upscalem2#0', 'upscalem2#1', _s('dm8'), _u('dm4')),
        ('upscalem3#0', 'upscalem3#1', _s('dm4'), _u('dm2')),
        ('upscalem4#0', 'upscalem4#1', _s('dm2'), _u('dm1')),
        ('out_conv#0', 'out_conv#1', _s('d2'), _c()),
        ('out_conv1#0', 'out_conv1#1', _s('d2'), _c()),
        ('out_conv2#0', 'out_conv2#1', _s('d2'), _c()),
        ('out_conv3#0', 'out_conv3#1', _s('d2'), _c()),
        ('out_convm#0', 'out_convm#1', _s('dm1'), _c()),
    ]
    return w


def _inter_names(has_t: bool):
    """inter 的参数名顺序（pth 里就是这些键）"""
    keys = ['dense1#0', 'dense1#1', 'dense2#0', 'dense2#1']
    if not has_t:
        keys += ['upscale1#0', 'upscale1#1']
    return keys


# ────────────────────────────── 通道映射 ──────────────────────────────

def _mk_map(old: int, new: int, score: Optional[np.ndarray] = None):
    """返回 (g, cnt): g[j] = 新通道 j 来自哪个旧通道; cnt[i] = 旧通道 i 被复制成几份。"""
    old = int(old); new = int(new)
    if old <= 0 or new <= 0:
        raise DimsError('非法通道数: %d -> %d' % (old, new))
    if new == old:
        return np.arange(old, dtype=np.int64), np.ones(old, dtype=np.int64)
    if new > old:
        extra = np.arange(new - old, dtype=np.int64) % old
        g = np.concatenate([np.arange(old, dtype=np.int64), extra])
    else:
        if score is not None and len(score) == old:
            keep = np.sort(np.argsort(-np.asarray(score, dtype=np.float64))[:new])
            g = keep.astype(np.int64)
        else:
            g = np.arange(new, dtype=np.int64)
    cnt = np.bincount(g, minlength=old).astype(np.int64)
    return g, cnt


def _g_out(desc, maps):
    kind = desc[0]
    if kind == 'c':
        return None
    m = maps[desc[1]]
    if kind == 's':
        return m['g']
    if kind == 'u':
        # upscale: conv 输出 = 4 组切片（TF depth_to_space 顺序：s*C_out + c）
        #   nn.depth_to_space: out[c,h*r+i,w*r+j] = in[(i*r+j)*C_out + c]
        # 所以 conv 输出通道 k: c = k % C_out, s = k // C_out
        g = m['g']
        newC = len(g)
        oldC = int(np.asarray(m['cnt']).shape[0])
        j = np.arange(newC * 4, dtype=np.int64)
        c = j % newC
        s = j // newC
        return s * oldC + g[c]
    raise DimsError('未知空间类型: ' + str(desc))


def _g_in(desc, maps):
    """返回 (g | None, div | None)；div 是「输入通道被复制了几份」的除数。"""
    kind = desc[0]
    if kind == 'c':
        return None, None
    if kind != 's':
        raise DimsError('输入空间不能是 upscale 型: ' + str(desc))
    m = maps[desc[1]]
    g = m['g']
    div = m['cnt'][g].astype(np.float64)
    return g, div


# ────────────────────────────── 分数（缩窄时挑通道用） ──────────────────────────────

def _acc_score(scores, name, vec):
    v = np.asarray(vec, dtype=np.float64).ravel()
    if name not in scores or scores[name].shape != v.shape:
        scores[name] = np.zeros(v.shape, dtype=np.float64)
    scores[name] = scores[name] + v * v


def _score_conv(scores, W, in_desc, out_desc):
    # 输入侧：每个输入通道的权重的 L2（对 out 与 kernel 求和）
    if in_desc[0] == 's':
        _acc_score(scores, in_desc[1], np.sqrt((W.astype(np.float64) ** 2).sum(axis=(0, 2, 3))))
    if out_desc[0] == 's':
        _acc_score(scores, out_desc[1], np.sqrt((W.astype(np.float64) ** 2).sum(axis=(1, 2, 3))))
    elif out_desc[0] == 'u':
        co = W.shape[0]
        e2 = (W.astype(np.float64) ** 2).sum(axis=(1, 2, 3))
        v = e2.reshape(4, co // 4).sum(axis=0)      # TF 顺序：4 组切片 × C_out
        _acc_score(scores, out_desc[1], np.sqrt(v))


# ────────────────────────────── 计划 ──────────────────────────────

@dataclass
class DimsPlan:
    model_dir: Path
    model_name: str
    dat_path: Path
    dat_data: dict
    dat_protocol: int
    archi: str
    has_t: bool
    old_dims: Dict[str, int]
    new_dims: Dict[str, int]
    files: List[Tuple[Path, List[np.ndarray], dict]] = field(default_factory=list)
    need: bool = False
    maps: dict = field(default_factory=dict)


def _peek_meta(path: Path):
    """只读 zip 里的 _names.json（不读权重数组）：返回 (keys, shapes)。"""
    if not path.is_file():
        raise DimsError('缺权重文件: ' + path.name)
    try:
        with zipfile.ZipFile(path, 'r') as z:
            if '_names.json' not in z.namelist():
                raise DimsError(path.name + ' 没有 _names.json（旧格式权重）')
            meta = json.loads(z.read('_names.json').decode('utf-8'))
    except DimsError:
        raise
    except Exception as e:                                          # noqa: BLE001
        raise DimsError(path.name + ' 读 _names.json 失败（' + type(e).__name__ + ': ' + str(e) + '）')
    keys = [str(k) for k in (meta.get('keys') or [])]
    shapes = [tuple(int(x) for x in s) for s in (meta.get('shapes') or [])]
    if len(keys) != len(shapes):
        raise DimsError(path.name + ' 的 _names.json keys/shapes 长度不一致')
    return keys, shapes


def _read_dims_from_pths(model_dir: Path, model_name: str):
    """从权重形状反推旧维度 (e, ae, d, dmask)；返回 (dims, has_t)。只读 _names.json。"""
    p_enc = model_dir / (model_name + '_encoder.pth')
    p_int = model_dir / (model_name + '_inter.pth')
    p_dec = model_dir / (model_name + '_decoder_src.pth')
    ke, se = _peek_meta(p_enc)
    ki, si = _peek_meta(p_int)
    kd, sd = _peek_meta(p_dec)
    ke_i = {k: i for i, k in enumerate(ke)}
    ki_i = {k: i for i, k in enumerate(ki)}
    kd_i = {k: i for i, k in enumerate(kd)}
    for nm, idx in (('down1#0', ke_i), ('dense1#0', ki_i), ('res0#1', kd_i), ('out_convm#0', kd_i)):
        if nm not in idx:
            raise DimsError('权重里找不到参数 ' + nm + '（名字表对不上？）')
    has_t = 'res1#0' in ke_i
    e = int(se[ke_i['down1#0']][0])
    ae = int(si[ki_i['dense1#0']][1])
    d = int(sd[kd_i['res0#1']][0]) // 8
    dm = int(sd[kd_i['out_convm#0']][1])
    return {'e_dims': e, 'ae_dims': ae, 'd_dims': d, 'd_mask_dims': dm}, has_t


def _resolve_name(model_dir: Path, model_name: Optional[str]) -> str:
    """把用户给的模型名（DF-UD416WF 或 DF-UD416WF_SAEHD）归一成文件前缀。"""
    if model_name:
        nm = str(model_name)
        if (model_dir / (nm + '_encoder.pth')).is_file():
            return nm
        if (model_dir / (nm + '_SAEHD_encoder.pth')).is_file():
            return nm + '_SAEHD'
        raise DimsError('找不到模型 ' + nm + ' 的权重（' + nm + '_encoder.pth / '
                        + nm + '_SAEHD_encoder.pth）')
    cands = sorted(p.name[:-len('_encoder.pth')] for p in model_dir.glob('*_encoder.pth'))
    if len(cands) != 1:
        raise DimsError('目录里有 ' + str(len(cands)) + ' 个模型 encoder.pth，需要指定 --model-name')
    return cands[0]


def infer_dims(model_dir, model_name=None):
    """读当前权重里的维度（不用 dat）。返回 dict 或抛 DimsError。"""
    model_dir = Path(model_dir)
    model_name = _resolve_name(model_dir, model_name)
    dims, _has_t = _read_dims_from_pths(model_dir, model_name)
    return dims


def _axis_map_in(desc, maps):
    return _g_in(desc, maps)


def _axis_map_out(desc, maps):
    return _g_out(desc, maps)


def _xf_conv(W, b, in_desc, out_desc, maps):
    g_in, div = _g_in(in_desc, maps)
    g_out = _g_out(out_desc, maps)
    Wn = W
    if g_out is not None:
        Wn = Wn[g_out]
    if g_in is not None:
        Wn = Wn[:, g_in]
    if div is not None:
        Wn = Wn / div[None, :, None, None]
    Wn = np.ascontiguousarray(Wn.astype(W.dtype, copy=False))
    bn = b
    if b is not None:
        if g_out is not None:
            bn = b[g_out]
        bn = np.ascontiguousarray(bn.astype(b.dtype, copy=False))
    return Wn, bn


def _xf_dense1(W, b, maps, grid2, old_e8, new_e8):
    """dense1: (e8*grid2, ae) —— 行 = e8 通道（通道优先展平），列 = ae。"""
    ae_old = W.shape[1]
    W3 = W.reshape(old_e8, grid2, ae_old)
    g8 = maps['e8']['g']; cnt8 = maps['e8']['cnt'][g8].astype(np.float64)
    ga = maps['ae']['g']
    Wn = W3[g8] / cnt8[:, None, None]
    Wn = Wn[:, :, ga]
    Wn = np.ascontiguousarray(Wn.reshape(new_e8 * grid2, len(ga)).astype(W.dtype, copy=False))
    bn = np.ascontiguousarray(b[ga].astype(b.dtype, copy=False))
    return Wn, bn


def _xf_dense2(W, b, maps, low2, old_aeo, new_aeo):
    """dense2: (ae, aeo*low2) —— 行 = ae，列 = aeo 通道（通道优先展平）。"""
    ae_old = W.shape[0]
    ga = maps['ae']['g']; cnta = maps['ae']['cnt'][ga].astype(np.float64)
    go = maps['aeo']['g']
    W3 = W.reshape(ae_old, old_aeo, low2)
    Wn = W3[ga] / cnta[:, None, None]
    Wn = Wn[:, go, :]
    Wn = np.ascontiguousarray(Wn.reshape(len(ga), new_aeo * low2).astype(W.dtype, copy=False))
    b3 = b.reshape(old_aeo, low2)
    bn = np.ascontiguousarray(b3[go].reshape(new_aeo * low2).astype(b.dtype, copy=False))
    return Wn, bn


def plan_dims(model_dir, model_name=None, *, e_dims=None, ae_dims=None, d_dims=None,
              d_mask_dims=None) -> DimsPlan:
    model_dir = Path(model_dir)
    model_name = _resolve_name(model_dir, model_name)
    dat_path = model_dir / (model_name + '_data.dat')
    if not dat_path.is_file():
        raise DimsError('缺少 ' + dat_path.name)
    dat_data, proto = ri._read_dat(dat_path)
    opts = dat_data.get('options') or {}
    archi = str(opts.get('archi') or '').strip()
    parsed = ri._parse_archi(archi)
    if parsed is None:
        raise DimsError('无法解析 archi=' + repr(archi))
    atype, aopts, amod = parsed
    if atype != 'df':
        raise DimsError('维度转换目前只支持 df 架构（当前 archi=' + archi + '）')
    if amod and amod != 'c':
        raise DimsError('DFLite 修饰符（' + archi + '）不支持维度转换')
    aopts = aopts or ''
    has_t = 't' in aopts

    old_dims, has_t2 = _read_dims_from_pths(model_dir, model_name)
    if has_t2 != has_t:
        has_t = has_t2          # 以权重为准

    want = {}
    for k, v in (('e_dims', e_dims), ('ae_dims', ae_dims), ('d_dims', d_dims),
                 ('d_mask_dims', d_mask_dims)):
        if v is None:
            want[k] = int(old_dims[k])
        else:
            try:
                want[k] = int(v)
            except (TypeError, ValueError):
                raise DimsError('%s 不是整数: %r' % (k, v))
    for k in _DIM_KEYS:
        if want[k] < 8 or want[k] > 2048:
            raise DimsError('%s=%d 超出范围（8~2048）' % (k, want[k]))
    if has_t and want['e_dims'] != old_dims['e_dims']:
        pass

    plan = DimsPlan(model_dir=model_dir, model_name=model_name, dat_path=dat_path,
                    dat_data=dat_data, dat_protocol=proto, archi=archi, has_t=has_t,
                    old_dims=dict(old_dims), new_dims=dict(want))
    plan.need = any(want[k] != old_dims[k] for k in _DIM_KEYS)
    if not plan.need:
        return plan

    # 读三份权重
    p_enc = model_dir / (model_name + '_encoder.pth')
    p_int = model_dir / (model_name + '_inter.pth')
    p_dec_s = model_dir / (model_name + '_decoder_src.pth')
    p_dec_d = model_dir / (model_name + '_decoder_dst.pth')
    enc_w, enc_k, enc_m = _load_pth(p_enc)
    int_w, int_k, int_m = _load_pth(p_int)
    decs = []
    for p_dec in (p_dec_s, p_dec_d):
        if p_dec.is_file():
            decs.append((p_dec, *_load_pth(p_dec)))
    if not decs:
        raise DimsError('缺少 decoder_src.pth')

    e_old, e_new = old_dims['e_dims'], want['e_dims']
    ae_old, ae_new = old_dims['ae_dims'], want['ae_dims']
    d_old, d_new = old_dims['d_dims'], want['d_dims']
    dm_old, dm_new = old_dims['d_mask_dims'], want['d_mask_dims']

    # ---- 通道映射：先按旧尺寸建（缩窄时用评分挑通道）----
    maps = {}
    for kw, name in ((1, 'e1'), (2, 'e2'), (4, 'e4'), (8, 'e8')):
        g, c = _mk_map(e_old * kw, e_new * kw)
        maps[name] = {'g': g, 'cnt': c}
    for kw, name in ((8, 'd8'), (4, 'd4'), (2, 'd2'), (1, 'd1')):
        g, c = _mk_map(d_old * kw, d_new * kw)
        maps[name] = {'g': g, 'cnt': c}
    for kw, name in ((8, 'dm8'), (4, 'dm4'), (2, 'dm2'), (1, 'dm1')):
        g, c = _mk_map(dm_old * kw, dm_new * kw)
        maps[name] = {'g': g, 'cnt': c}
    g, c = _mk_map(ae_old, ae_new)
    maps['ae'] = {'g': g, 'cnt': c}
    maps['aeo'] = {'g': g, 'cnt': c}        # df: ae_out == ae

    # ---- 分数（缩窄时用；加宽时不用）----
    if any(want[k] < old_dims[k] for k in _DIM_KEYS):
        scores = {}
        for spec in _encoder_specs(has_t):
            i = enc_k.index(spec[0])
            _score_conv(scores, enc_w[i], spec[2], spec[3])
        for p_dec, dw, dk, dm_ in decs:
            for spec in _decoder_specs(has_t):
                i = dk.index(spec[0])
                _score_conv(scores, dw[i], spec[2], spec[3])
        # 用分数重建 map（只影响缩窄的 space）
        def _space_sizes(name):
            if name in ('ae', 'aeo'):
                return ae_old, ae_new
            if name.startswith('dm'):
                kw = int(name[2:]); return dm_old * kw, dm_new * kw
            if name.startswith('d'):
                kw = int(name[1:]); return d_old * kw, d_new * kw
            if name.startswith('e'):
                kw = int(name[1:]); return e_old * kw, e_new * kw
            raise DimsError('未知空间 ' + name)
        for name in list(maps):
            if name in scores:
                oldn, newn = _space_sizes(name)
                g2, c2 = _mk_map(oldn, newn, score=scores[name])
                maps[name] = {'g': g2, 'cnt': c2}
        # ae 被两个空间共用 → 重新对齐（同一个 g）
        maps['aeo'] = maps['ae']

    # ---- encoder ----
    enc_i = {k: i for i, k in enumerate(enc_k)}
    new_enc = list(enc_w)
    for wn, bn, ind, outd in _encoder_specs(has_t):
        iw = enc_i[wn]; ib = enc_i[bn]
        nw, nb = _xf_conv(enc_w[iw], enc_w[ib], ind, outd, maps)
        new_enc[iw] = nw
        new_enc[ib] = nb
    _check_used(enc_k, [s[0] for s in _encoder_specs(has_t)] + [s[1] for s in _encoder_specs(has_t)], 'encoder')

    # ---- inter ----
    int_i = {k: i for i, k in enumerate(int_k)}
    new_int = list(int_w)
    W1 = int_w[int_i['dense1#0']]; b1 = int_w[int_i['dense1#1']]
    W2 = int_w[int_i['dense2#0']]; b2 = int_w[int_i['dense2#1']]
    e8_old = 8 * e_old; e8_new = 8 * e_new
    I = W1.shape[0]
    if I % e8_old != 0:
        raise DimsError('inter dense1 行数 %d 不是 8*e_dims(%d) 的整数倍' % (I, e8_old))
    grid2 = I // e8_old
    O = W2.shape[1]
    if O % (ae_old) != 0:
        raise DimsError('inter dense2 列数 %d 不是 ae_dims(%d) 的整数倍' % (O, ae_old))
    low2 = O // ae_old
    nW1, nb1 = _xf_dense1(W1, b1, maps, grid2, e8_old, e8_new)
    nW2, nb2 = _xf_dense2(W2, b2, maps, low2, ae_old, ae_new)
    new_int[int_i['dense1#0']] = nW1; new_int[int_i['dense1#1']] = nb1
    new_int[int_i['dense2#0']] = nW2; new_int[int_i['dense2#1']] = nb2
    inames = ['dense1#0', 'dense1#1', 'dense2#0', 'dense2#1']
    if not has_t:
        iw = int_i['upscale1#0']; ib = int_i['upscale1#1']
        nw, nb = _xf_conv(int_w[iw], int_w[ib], _s('aeo'), _u('aeo'), maps)
        new_int[iw] = nw; new_int[ib] = nb
        inames += ['upscale1#0', 'upscale1#1']
    _check_used(int_k, inames, 'inter')

    # ---- decoders ----
    out_files = [(p_enc, new_enc, enc_m), (p_int, new_int, int_m)]
    for p_dec, dw, dk, dm_ in decs:
        di = {k: i for i, k in enumerate(dk)}
        new_d = list(dw)
        names_used = []
        for wn, bn, ind, outd in _decoder_specs(has_t):
            iw = di[wn]; ib = di[bn]
            nw, nb = _xf_conv(dw[iw], dw[ib], ind, outd, maps)
            new_d[iw] = nw; new_d[ib] = nb
            names_used += [wn, bn]
        _check_used(dk, names_used, p_dec.name)
        out_files.append((p_dec, new_d, dm_))

    # ---- skip fusion（-c 分支）：SkipFusion color 的 c1 输入=e1 / c2 输出=d2 空间 ----
    #   c1#0 [16, e_dims, 1, 1]：输入吃 encoder E1（e1 空间），按 Net2Wider 输入规则
    #         （按复制份数除以 div）映射；
    #   c2#0 [2*d_dims, 16, 1, 1]：输出注入 decoder 阶段（d2 空间），按 g 复制输出通道。
    # detail_*.pth 与 d_dims 无关（3→16→16→3），不动。
    for _suf in ('_skip_src.pth', '_skip_dst.pth', '_skip_fuse.pth'):
        p_sk = model_dir / (model_name + _suf)
        if not p_sk.is_file():
            continue
        sk_w, sk_k, sk_m = _load_pth(p_sk)
        ski = {k: i for i, k in enumerate(sk_k)}
        if 'c1#0' not in ski or 'c2#0' not in ski:
            raise DimsError(p_sk.name + ' 里找不到 SkipFusion color 的参数（c1/c2）—— '
                            '只有 color 模式的 skip 支持维度转换')
        new_sk = list(sk_w)
        # c1: 输入通道 = e1 空间（e_dims）
        g_e1, div_e1 = _g_in(_s('e1'), maps)
        W1 = sk_w[ski['c1#0']]
        if int(W1.shape[1]) != int(e_old):
            raise DimsError(p_sk.name + ' c1 输入通道 %d != e_dims(%d)' % (W1.shape[1], e_old))
        new_sk[ski['c1#0']] = np.ascontiguousarray(
            (W1[:, g_e1, :, :] / div_e1[None, :, None, None]).astype(W1.dtype, copy=False))
        new_sk[ski['c1#1']] = np.ascontiguousarray(sk_w[ski['c1#1']])
        # c2: 输出通道 = d2 空间（2*d_dims），复制输出通道（不缩放，下游输入层已除份数）
        g_d2 = _g_out(_s('d2'), maps)
        W2 = sk_w[ski['c2#0']]
        if int(W2.shape[0]) != int(d_old) * 2:
            raise DimsError(p_sk.name + ' c2 输出通道 %d != 2*d_dims(%d)' % (W2.shape[0], d_old * 2))
        new_sk[ski['c2#0']] = np.ascontiguousarray(W2[g_d2])
        new_sk[ski['c2#1']] = np.ascontiguousarray(sk_w[ski['c2#1']][g_d2])
        _check_used(sk_k, ['c1#0', 'c1#1', 'c2#0', 'c2#1'], p_sk.name)
        out_files.append((p_sk, new_sk, sk_m))

    plan.files = out_files
    plan.maps = {k: {'g': np.asarray(v['g']).copy(), 'cnt': np.asarray(v['cnt']).copy()}
                 for k, v in maps.items()}
    plan._decoder_src_path = p_dec_s      # noqa: SLF001
    return plan


def _check_used(keys, used, label):
    used_set = set(used)
    unused = [k for k in keys if k not in used_set]
    if unused:
        raise DimsError(label + ' 里有没识别的参数名: ' + ', '.join(unused[:8])
                        + (' …' if len(unused) > 8 else ''))
    missing = [k for k in used_set if k not in set(keys)]
    if missing:
        raise DimsError(label + ' 缺少参数: ' + ', '.join(missing[:8]))


# ────────────────────────────── 缩窄的 LS 重建（数据驱动的“优解”） ──────────────────────────────
#
# 纯选通道（Net2Wider 的缩窄方向）是有损的：实测 ae 400->320 face cos ~0.92、
# d 80->64 ~0.62。但缩窄后的新层形状变窄，**下游层的输入通道变少** —— 可以把下游
# 卷积/全连接"重训"一遍：用数据集里的几张对齐脸做探针，跑一遍旧模型记录每层
# 激活（pre-activation），再逐层用最小二乘把新层权重拟合到旧激活上（形状缩了也
# 照样最小二乘）。实测：
#   ae 400->320:  0.92  -> 0.995 （重建 decoder 的 upscale0/upscalem0）
#   d  80->64 :  0.62  -> 0.986 （重建整条 decoder 链路）
# 探针图来自 dat options 的 src / dst（aligned 目录）；找不到就跳过（退回纯选通道）。

def _resolve_dir(v):
    if not v:
        return None
    cands = [Path(str(v))]
    try:
        cands.append(Path(ri.REPO) / str(v))
        cands.append(Path(ri.REPO) / 'workspace' / str(v))
    except Exception:
        pass
    for c in cands:
        try:
            if c.is_dir():
                return c
        except OSError:
            pass
    return None


def _pick_probe_images(opts, limit: int = 8):
    for key in ('src', 'dst', 'pretrain_dataset_path'):
        d = _resolve_dir(opts.get(key))
        if d is None:
            continue
        fs = []
        try:
            for q in sorted(d.iterdir()):
                if q.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp'):
                    fs.append(q)
        except OSError:
            continue
        if len(fs) >= 2:
            step = max(1, len(fs) // limit)
            return fs[::step][:limit]
    return []


def _load_probe_tensor(files, res: int):
    import cv2
    arr = []
    for f in files:
        try:
            im = cv2.imread(str(f), cv2.IMREAD_COLOR)
        except Exception:
            im = None
        if im is None:
            continue
        im = im[:, :, ::-1]
        if im.shape[0] != res or im.shape[1] != res:
            im = cv2.resize(im, (res, res), interpolation=cv2.INTER_AREA)
        arr.append(im.astype(np.float32) / 127.5 - 1.0)
    if len(arr) < 2:
        return None
    x = np.stack(arr).transpose(0, 3, 1, 2)
    return np.ascontiguousarray(x)


def _set_mod_weights(mod, arrs):
    import torch
    ws = mod.get_weights()
    if len(ws) != len(arrs):
        raise DimsError('模块权重个数不符: %d vs %d' % (len(ws), len(arrs)))
    with torch.no_grad():
        for i, (w, a) in enumerate(zip(ws, arrs)):
            a = np.ascontiguousarray(np.asarray(a))
            if tuple(w.shape) != tuple(a.shape):
                raise DimsError('param%d 形状不符 %s vs %s' % (i, tuple(w.shape), tuple(a.shape)))
            w.copy_(torch.from_numpy(a).to(w.device).to(w.dtype))


def _get_mod_weights(mod):
    return [np.ascontiguousarray(w.detach().cpu().numpy().copy()) for w in mod.get_weights()]


def _solve_ls(X, Y, lam: float = 1e-3):
    S, D = X.shape
    G = X.T @ X
    G = G + lam * (float(np.trace(G)) / max(D, 1)) * np.eye(D)
    return np.linalg.solve(G, X.T @ Y).T


def _sample_positions(HW: int, N: int, target: int = 16000, seed: int = 0):
    """随机挑位置采样（**不能用等步长**: 步长 86 这种偶数、宽度 416 也是偶数时，
    r=86k 永远落在偶数列 —— 半数像素从没进过拟合，全图误差反而比拟合前差）。
    随机位置且先排序；X / Y 用同一份 idx，位置严格对齐。"""
    rng = np.random.RandomState(seed)
    per = int(max(1, min(HW, target // max(1, N))))
    idx = rng.choice(HW, size=per, replace=False)
    idx.sort()
    return idx


def _unfold_sub(x, k: int, pad: int, idx):
    import torch.nn.functional as F
    N, C, H, W = x.shape
    out = []
    for i in range(N):
        u = F.unfold(x[i:i + 1], kernel_size=k, padding=pad)[0].T
        out.append(u[idx].float().numpy())
    X = np.concatenate(out, 0)
    return np.concatenate([X, np.ones((X.shape[0], 1), np.float32)], 1).astype(np.float64)


def _flat_sub(t, idx):
    N, C, H, W = t.shape
    return t.permute(0, 2, 3, 1).reshape(N, H * W, C)[:, idx, :].reshape(-1, C).numpy().astype(np.float64)


def _fit_conv(md, inp, tgt, k: int, pad: int):
    import torch
    N, C, H, W = inp.shape
    idx = _sample_positions(H * W, N)
    X = _unfold_sub(inp, k, pad, idx)
    Y = _flat_sub(tgt, idx)
    Ws = _solve_ls(X, Y)
    w = Ws[:, :-1].reshape(tuple(md.weight.shape)).astype(np.float32)
    md.weight.data.copy_(torch.from_numpy(w))
    if md.bias is not None:
        md.bias.data.copy_(torch.from_numpy(Ws[:, -1].astype(np.float32)))


def _decoder_steps(has_t: bool):
    if not has_t:
        return [('u', 'upscale0', 'd8'), ('r', 'res0', 'd8'),
                ('u', 'upscale1', 'd4'), ('r', 'res1', 'd4'),
                ('u', 'upscale2', 'd2'), ('r', 'res2', 'd2')]
    return [('u', 'upscale0', 'd8'), ('r', 'res0', 'd8'),
            ('u', 'upscale1', 'd8'), ('r', 'res1', 'd8'),
            ('u', 'upscale2', 'd4'), ('r', 'res2', 'd4'),
            ('u', 'upscale3', 'd2'), ('r', 'res3', 'd2')]


def _mask_steps(has_t: bool, has_d: bool):
    if has_t:
        s = [('u', 'upscalem0', 'dm8'), ('u', 'upscalem1', 'dm8'),
             ('u', 'upscalem2', 'dm4'), ('u', 'upscalem3', 'dm2')]
        if has_d:
            s.append(('u', 'upscalem4', 'dm1'))
        return s
    s = [('u', 'upscalem0', 'dm8'), ('u', 'upscalem1', 'dm4'), ('u', 'upscalem2', 'dm2')]
    if has_d:
        s.append(('u', 'upscalem3', 'dm1'))
    return s


def _decoder_forward_tg(dec, z, steps, out_spec, refit_tg=None, maps=None,
                        do_refit: bool = False, narrowed=None, in_space0: str = 'aeo'):
    """走一遍 decoder 链路：记录每层 pre-act（tg）；do_refit 时只对「形状真的变了」的层
    （输入或输出通道空间被缩窄）做 LS 拟合，形状没变的层保持原权重不碰 ——
    否则会把没必要的层也一并扰动（ae 缩窄时只有 upscale0/upscalem0 的输入变窄）。"""
    import torch.nn.functional as F
    from core.leras import nn as _nn
    leaky = lambda t, a: F.leaky_relu(t, a)
    d2s = lambda t: _nn.depth_to_space(t, 2)
    narrowed = nested = narrowed or set()
    tg = {}
    x = z
    prev = in_space0
    for kind, name, space in steps:
        mod = getattr(dec, name)
        need = bool(do_refit and (space in narrowed or prev in narrowed))
        if kind == 'u':
            if need:
                kp = maps[space]['g']
                oldC = int(np.asarray(maps[space]['cnt']).shape[0])
                idx = np.concatenate([s * oldC + kp for s in range(4)])
                _fit_conv(mod.conv1, x, refit_tg[name][:, idx], 3, 1)
            p = mod.conv1(x)
            tg[name] = p
            x = d2s(leaky(p, 0.1))
        else:
            if need:
                kp = maps[space]['g']
                _fit_conv(mod.conv1, x, refit_tg[name + '#c1'][:, kp], 3, 1)
            p = mod.conv1(x)
            tg[name + '#c1'] = p
            h = leaky(p, 0.2)
            if need:
                kp = maps[space]['g']
                _fit_conv(mod.conv2, h, refit_tg[name + '#c2'][:, kp], 3, 1)
            p2 = mod.conv2(h)
            tg[name + '#c2'] = p2
            x = leaky(x + p2, 0.2)
        prev = space
    need_out = bool(do_refit and (prev in narrowed))
    if out_spec == 'main':
        convs = [('o0', dec.out_conv, 1, 0)]
        if hasattr(dec, 'out_conv1'):
            convs += [('o1', dec.out_conv1, 3, 1), ('o2', dec.out_conv2, 3, 1),
                      ('o3', dec.out_conv3, 3, 1)]
        for nm, md, k, pad in convs:
            if need_out:
                _fit_conv(md, x, refit_tg[nm], k, pad)
            tg[nm] = md(x)
    else:
        md = dec.out_convm
        if need_out:
            _fit_conv(md, x, refit_tg['om'], 1, 0)
        tg['om'] = md(x)
    return tg


def _build_df_modules(archi: str, res: int, e: int, ae: int, d: int, dm: int):
    from core.leras.archis.DeepFakeArchi import DeepFakeArchi
    parsed = ri._parse_archi(archi)
    aopts = (parsed[1] if parsed else 'ud') or 'ud'
    A = DeepFakeArchi(res, opts=aopts)
    enc = A.Encoder(in_ch=3, e_ch=e, name='encoder')
    inter = A.Inter(in_ch=enc.get_out_ch() * enc.get_out_res(res) ** 2,
                    ae_ch=ae, ae_out_ch=ae, name='inter')
    decs = {}
    for nm in ('decoder_src', 'decoder_dst'):
        decs[nm] = A.Decoder(in_ch=inter.get_out_ch(), d_ch=d, d_mask_ch=dm, name=nm)
    return enc, inter, decs


def _plan_arrays(plan):
    out = {}
    suf = {'_encoder.pth': 'encoder', '_inter.pth': 'inter',
           '_decoder_src.pth': 'decoder_src', '_decoder_dst.pth': 'decoder_dst'}
    for p, arrs, meta in plan.files:
        for k, v in suf.items():
            if p.name.endswith(k):
                out[v] = arrs
    return out


def _refine_plan_with_probes(plan, verbose: bool = True) -> bool:
    """缩窄后：用数据集探针图，对 decoder 各层做逐层最小二乘重建（原地改 plan.files）。"""
    od, nd = plan.old_dims, plan.new_dims
    narrowed = {k: int(nd[k]) < int(od[k]) for k in _DIM_KEYS}
    if not any(narrowed.values()):
        return False
    # 只缩了 e_dims：decoder 各空间形状没变，不需要（也没法单靠 decoder 补）重建
    if not (narrowed['ae_dims'] or narrowed['d_dims'] or narrowed['d_mask_dims']):
        return False
    opts = (plan.dat_data.get('options') or {})
    res = int(opts.get('resolution') or 0)
    if res < 64:
        return False
    archi = str(opts.get('archi') or plan.archi or '')
    parsed = ri._parse_archi(archi)
    aopts = (parsed[1] if parsed else 'ud') or 'ud'
    has_t = 't' in aopts
    has_d = 'd' in aopts

    files = _pick_probe_images(opts, limit=24)
    if len(files) < 2:
        if verbose:
            print('  [REFIT] 跳过：数据集目录没找到探针图片（退回纯选通道）')
        return False
    x = _load_probe_tensor(files, res)
    if x is None:
        if verbose:
            print('  [REFIT] 跳过：探针图片读不出来')
        return False

    import torch
    from core.leras import nn as _nn

    dev_old = getattr(_nn, 'device', None)
    inited_here = False
    try:
        if getattr(_nn, 'torch', None) is None:
            _nn.initialize(device_config=_nn.DeviceConfig.CPU(), data_format='NCHW')
            inited_here = True
        elif dev_old is not None:
            _nn.device = torch.device('cpu')          # 一律 CPU 跑探针（不动训练显存）
        dev = getattr(_nn, 'device', None) or torch.device('cpu')
        xt = torch.from_numpy(x).to(dev)

        root = Path(plan.model_dir)
        prefix = plan.model_name
        enc0, int0, decs0 = _build_df_modules(archi, res, int(od['e_dims']), int(od['ae_dims']),
                                              int(od['d_dims']), int(od['d_mask_dims']))
        enc0.load_weights(str(root / (prefix + '_encoder.pth')))
        int0.load_weights(str(root / (prefix + '_inter.pth')))
        decs0['decoder_src'].load_weights(str(root / (prefix + '_decoder_src.pth')))
        has_dst = (root / (prefix + '_decoder_dst.pth')).is_file()
        if has_dst:
            decs0['decoder_dst'].load_weights(str(root / (prefix + '_decoder_dst.pth')))

        steps_main = _decoder_steps(has_t)
        steps_mask = _mask_steps(has_t, has_d)
        with torch.no_grad():
            z0 = int0(_nn.flatten(enc0(xt)))
        old_tg = {}
        with torch.no_grad():
            for nm in (('decoder_src', 'decoder_dst') if has_dst else ('decoder_src',)):
                old_tg[nm + '_main'] = _decoder_forward_tg(decs0[nm], z0, steps_main, 'main')
                old_tg[nm + '_mask'] = _decoder_forward_tg(decs0[nm], z0, steps_mask, 'mask')
        del enc0, int0, decs0, z0
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

        arrs = _plan_arrays(plan)
        enc1, int1, decs1 = _build_df_modules(archi, res, int(nd['e_dims']), int(nd['ae_dims']),
                                              int(nd['d_dims']), int(nd['d_mask_dims']))
        _set_mod_weights(enc1, arrs['encoder'])
        _set_mod_weights(int1, arrs['inter'])
        _set_mod_weights(decs1['decoder_src'], arrs['decoder_src'])
        if has_dst and 'decoder_dst' in arrs:
            _set_mod_weights(decs1['decoder_dst'], arrs['decoder_dst'])
        with torch.no_grad():
            z1 = int1(_nn.flatten(enc1(xt)))
        del enc1, int1
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

        ns = set()
        if int(nd['ae_dims']) != int(od['ae_dims']):
            ns |= {'ae', 'aeo'}
        if int(nd['e_dims']) != int(od['e_dims']):
            ns |= {'e1', 'e2', 'e4', 'e8'}
        if int(nd['d_dims']) != int(od['d_dims']):
            ns |= {'d8', 'd4', 'd2', 'd1'}
        if int(nd['d_mask_dims']) != int(od['d_mask_dims']):
            ns |= {'dm8', 'dm4', 'dm2', 'dm1'}
        do_main = bool(ns & {'ae', 'aeo', 'd8', 'd4', 'd2', 'd1'})
        do_mask = bool(ns & {'ae', 'aeo', 'dm8', 'dm4', 'dm2', 'dm1'})
        maps = plan.maps
        with torch.no_grad():
            for nm in (('decoder_src', 'decoder_dst') if has_dst else ('decoder_src',)):
                dec = decs1[nm]
                if do_main:
                    _decoder_forward_tg(dec, z1, steps_main, 'main',
                                        refit_tg=old_tg[nm + '_main'], maps=maps,
                                        do_refit=True, narrowed=ns)
                if do_mask:
                    _decoder_forward_tg(dec, z1, steps_mask, 'mask',
                                        refit_tg=old_tg[nm + '_mask'], maps=maps,
                                        do_refit=True, narrowed=ns)
                if verbose:
                    print('  [REFIT] %s 逐层 LS 重建完成（main=%s mask=%s）' % (nm, do_main, do_mask))

        for p, arrs_, meta in plan.files:
            if p.name.endswith('_decoder_src.pth'):
                arrs_[:] = _get_mod_weights(decs1['decoder_src'])
            elif p.name.endswith('_decoder_dst.pth') and has_dst:
                arrs_[:] = _get_mod_weights(decs1['decoder_dst'])
        del decs1, old_tg
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        return True
    except Exception as e:                                   # noqa: BLE001
        if verbose:
            print('  [REFIT] 失败，退回纯选通道：%s: %s' % (type(e).__name__, e))
        return False
    finally:
        if inited_here:
            pass
        elif dev_old is not None:
            try:
                _nn.device = dev_old
            except Exception:
                pass


# ────────────────────────────── 执行 / 回滚 ──────────────────────────────

def apply_dims_plan(plan: DimsPlan, verbose: bool = True) -> List[Path]:
    if not plan.need:
        return []
    # 缩窄：先用探针图做 LS 重建（改 plan.files 里的数组；旧文件此刻还在磁盘上）
    try:
        if any(int(plan.new_dims[k]) < int(plan.old_dims[k]) for k in _DIM_KEYS):
            _refine_plan_with_probes(plan, verbose=verbose)
    except Exception as _e:                                   # noqa: BLE001
        if verbose:
            print('  [REFIT] 跳过：%s: %s' % (type(_e).__name__, _e))
    stamp = time.strftime(_BACKUP_TS_FMT)
    targets = [p for p, _a, _m in plan.files] + [plan.dat_path]
    backups: List[Tuple[Path, Path]] = []
    touched: List[Path] = []
    try:
        for t in targets:
            b = t.with_name(t.name + '.bak.' + stamp)
            n = 2
            while b.exists():
                b = t.with_name(t.name + '.bak.' + stamp + '-' + str(n)); n += 1
            shutil.copy2(t, b)
            backups.append((t, b))
        for p, arrays, meta in plan.files:
            touched.append(p)
            _write_pth(p, arrays, meta)
            if verbose:
                print('  [WRITE ] ' + p.name + '  ' + str(len(arrays)) + ' 个张量')
        # dat: 改四个 dims + 附录
        data = plan.dat_data
        opts = data.get('options') or {}
        for k in _DIM_KEYS:
            opts[k] = int(plan.new_dims[k])
        data['options'] = opts
        hist = list(data.get(_HISTORY_KEY) or [])
        hist.append({'ts': time.strftime('%Y-%m-%d %H:%M:%S'),
                     'from': {k: int(plan.old_dims[k]) for k in _DIM_KEYS},
                     'to': {k: int(plan.new_dims[k]) for k in _DIM_KEYS},
                     'tool': 'resize_dims'})
        data[_HISTORY_KEY] = hist[-_HISTORY_MAX:]
        touched.append(plan.dat_path)
        ri._write_dat_atomic(plan.dat_path, data, plan.dat_protocol)
        if verbose:
            print('  [DAT   ] ' + plan.dat_path.name + '  options dims -> '
                  + ', '.join('%s=%d' % (k, plan.new_dims[k]) for k in _DIM_KEYS))
        # code_discriminator（true_face_power 用）的输入维度 = ae_dims：ae 变了它的
        # 权重形状就对不上 → load 失败会记 shape 事件 → ModelBase.save() 的闸门会
        # **一直**挡备份。跟优化器一样处理：改名退休，下次按新形状重建。
        if int(plan.new_dims['ae_dims']) != int(plan.old_dims['ae_dims']):
            for suf in ('_code_discriminator.pth', '_code_discriminator.pth.names.json'):
                f = plan.model_dir / (plan.model_name + suf)
                if not f.is_file():
                    continue
                b = f.with_name(f.name + '.bak.' + stamp)
                n = 2
                while b.exists():
                    b = f.with_name(f.name + '.bak.' + stamp + '-' + str(n)); n += 1
                os.replace(f, b)
                backups.append((f, b)); touched.append(f)
                if verbose:
                    print('  [RETIRE] ' + f.name + '（ae_dims 变了，输入形状不再匹配）')
        return [b for _, b in backups]
    except Exception as e:
        done = 0
        for t, b in backups:
            if t in touched:
                try:
                    tmp = t.with_name(t.name + '.restore.tmp')
                    shutil.copy2(b, tmp)
                    os.replace(tmp, t)
                    done += 1
                except Exception:
                    pass
        msg = str(e) if isinstance(e, DimsError) else (type(e).__name__ + ': ' + str(e))
        raise DimsError(msg + '；已回滚 ' + str(done) + '/' + str(len(touched)) + ' 个文件') from e


def resize_dims(model_dir, model_name=None, *, e_dims=None, ae_dims=None, d_dims=None,
                d_mask_dims=None, dry_run: bool = False, verbose: bool = True) -> bool:
    try:
        plan = plan_dims(model_dir, model_name, e_dims=e_dims, ae_dims=ae_dims,
                         d_dims=d_dims, d_mask_dims=d_mask_dims)
    except DimsError as e:
        if verbose:
            print('[ERROR] ' + str(e))
        return False
    if verbose:
        print('[dims] %s: %s -> %s' % (plan.model_name,
              ', '.join('%s=%d' % (k, plan.old_dims[k]) for k in _DIM_KEYS),
              ', '.join('%s=%d' % (k, plan.new_dims[k]) for k in _DIM_KEYS)))
    if not plan.need:
        if verbose:
            print('[OK] 维度没变，无需改动')
        return True
    if dry_run:
        for p, arrays, _m in plan.files:
            print('  [DRY] ' + p.name + ': ' + str([tuple(np.shape(a)) for a in arrays[:2]]))
        return True
    try:
        apply_dims_plan(plan, verbose=verbose)
    except DimsError as e:
        if verbose:
            print('[ERROR] ' + str(e))
        return False
    if verbose:
        print('[OK] 维度转换完成（旧权重已备份为 *.bak.<时间戳>）')
    return True


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description='SAEHD 维度转换（Net2WiderNet）')
    ap.add_argument('--model-dir', required=True, type=Path)
    ap.add_argument('--model-name', default=None)
    ap.add_argument('--e-dims', type=int, default=None)
    ap.add_argument('--ae-dims', type=int, default=None)
    ap.add_argument('--d-dims', type=int, default=None)
    ap.add_argument('--d-mask-dims', type=int, default=None)
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args(argv)
    ok = resize_dims(a.model_dir, a.model_name, e_dims=a.e_dims, ae_dims=a.ae_dims,
                     d_dims=a.d_dims, d_mask_dims=a.d_mask_dims, dry_run=a.dry_run)
    return 0 if ok else 2


if __name__ == '__main__':
    sys.exit(main())
