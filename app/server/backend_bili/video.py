"""B 站视频 API：列投稿、取播放地址、下载（从 4.0 的 core/biliauth/video_api.py 移植）。

和 4.0 的区别（2026-05 修）：
 · 任何接口失败都抛 http.BiliError（401 未登录 / 412 风控 / 502 网络），
   不再 except Exception: return [] 把失败伪装成「这个 UP 没视频」。
 · 下载走 DASH：view 拿 cid → player/wbi/playurl 拿 dash 音视频分流地址 →
   分别拉取 → ffmpeg 合流；清晰度按 qn 选（120=4K/116=1080P60/80=1080P/64=720P）。
 · ffmpeg 找不到时明确报错，不生成任何占位文件。
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import time
from functools import reduce
from pathlib import Path
from urllib.parse import quote, urlencode

from . import http
from .http import BiliError

_HEADERS = dict(http.HEADERS)
_JSON_HEADERS = dict(_HEADERS, Accept='application/json, text/plain, */*')

VIEW_URL = 'https://api.bilibili.com/x/web-interface/view'
PLAYURL_URL = 'https://api.bilibili.com/x/player/wbi/playurl'
ARC_SEARCH_URL = 'https://api.bilibili.com/x/space/wbi/arc/search'
NAV_URL = 'https://api.bilibili.com/x/web-interface/nav'

# qn：B 站清晰度代码
QN_MAP = {'best': 120, '1080': 80, '720': 64, '480': 32, '360': 16}

# WBI signing
_mixinKeyEncTab = [
    46, 47, 18, 2, 53, 8, 23, 32, 15, 50, 10, 31, 58, 3, 45, 35, 27, 43, 5, 49,
    33, 9, 42, 19, 29, 28, 14, 39, 12, 38, 41, 13, 37, 48, 7, 16, 24, 55, 40,
    61, 26, 17, 0, 1, 60, 51, 30, 4, 22, 25, 54, 21, 56, 59, 6, 63, 57, 62, 11,
    36, 20, 34, 44, 52
]

# WBI key cache with disk persistence (survives app restart)
_wbi_cache = {'img_key': '', 'sub_key': '', 'expires': 0}
_wbi_cache_file = None  # set on first use


def _get_wbi_cache_path():
    global _wbi_cache_file
    if _wbi_cache_file is None:
        # 缓存落盘仍在 app/server/.wbi_cache.json：本文件已在 backend_bili/ 下，
        # parents[1] 才是 server/。缓存位置不算模块归属，挪了等于让现场的老缓存白失效一次。
        _wbi_cache_file = Path(__file__).resolve().parents[1] / '.wbi_cache.json'
    return _wbi_cache_file


def _load_wbi_cache():
    p = _get_wbi_cache_path()
    if p.exists():
        try:
            import json
            d = json.loads(p.read_text('utf-8'))
            _wbi_cache.update(d)
        except Exception:
            pass


def _save_wbi_cache():
    import json
    try:
        _get_wbi_cache_path().write_text(json.dumps(_wbi_cache), 'utf-8')
    except Exception:
        pass


def _getMixinKey(orig: str):
    return reduce(lambda s, i: s + orig[i], _mixinKeyEncTab, '')[:32]


def _encWbi(params: dict, img_key: str, sub_key: str):
    mixin_key = _getMixinKey(img_key + sub_key)
    params['wts'] = round(time.time())
    params = dict(sorted(params.items()))
    params = {k: ''.join(filter(lambda c: c not in "!'()*", str(v))) for k, v in params.items()}
    query = '&'.join('%s=%s' % (k, quote(str(v))) for k, v in params.items())
    params['w_rid'] = hashlib.md5((query + mixin_key).encode()).hexdigest()
    return params


def _getWbiKeys(cookie_str: str = ''):
    """拿 WBI 签名用的 img_key / sub_key。内存 -> 磁盘 -> nav 接口三级缓存。"""
    now = time.time()
    if now < _wbi_cache['expires'] and _wbi_cache['img_key']:
        return (_wbi_cache['img_key'], _wbi_cache['sub_key'])
    _load_wbi_cache()
    if now < _wbi_cache['expires'] and _wbi_cache['img_key']:
        return (_wbi_cache['img_key'], _wbi_cache['sub_key'])

    h = {}
    if cookie_str:
        h['Cookie'] = cookie_str
    j = http.get_json(NAV_URL, headers=h, timeout=10, what='nav（WBI 密钥）')
    data = j.get('data') or {}
    wbi = data.get('wbi_img') or {}
    if not wbi.get('img_url') or not wbi.get('sub_url'):
        raise BiliError('nav 没返回 WBI 密钥（通常是 cookie 失效）', kind='not_logged_in')
    _wbi_cache['img_key'] = wbi['img_url'].rsplit('/', 1)[1].split('.')[0]
    _wbi_cache['sub_key'] = wbi['sub_url'].rsplit('/', 1)[1].split('.')[0]
    _wbi_cache['expires'] = now + 600  # cache for 10 minutes
    _save_wbi_cache()
    return (_wbi_cache['img_key'], _wbi_cache['sub_key'])


# ============================================================
# 投稿列表
# ============================================================
def fetch_up_page(mid: str, cookie_str: str = '', page: int = 1, ps: int = 30) -> dict:
    """拉某一页投稿（真实接口 /x/space/wbi/arc/search，需要 WBI 签名）。

    返回 {items, page, ps, total, has_more}；任何失败抛 BiliError。
    """
    mid = str(mid or '').strip()
    if not re.fullmatch(r'\d+', mid):
        raise BiliError('mid 必须是纯数字 UID：%r' % mid, kind='bad_request')
    page = max(1, int(page or 1))
    ps = min(50, max(1, int(ps or 30)))

    h = dict(_JSON_HEADERS)
    if cookie_str:
        h['Cookie'] = cookie_str

    img_key, sub_key = _getWbiKeys(cookie_str)
    params = _encWbi({'mid': mid, 'ps': ps, 'pn': page}, img_key, sub_key)
    j = http.get_json('%s?%s' % (ARC_SEARCH_URL, urlencode(params)),
                           headers=h, timeout=15,
                           what='投稿列表 /x/space/wbi/arc/search (mid=%s p%d)' % (mid, page))
    data = j.get('data') or {}
    pageinfo = data.get('page') or {}
    vlist = ((data.get('list') or {}).get('vlist') or [])

    items = []
    for v in vlist:
        title = (v.get('title') or '').strip()
        staff = v.get('staff')
        items.append({
            'bvid': v.get('bvid', ''),
            'title': title,
            'length': v.get('length', ''),      # "mm:ss" / "hh:mm:ss"
            'created': v.get('created', 0),
            'play': v.get('play', 0),
            'is_coop': ('合作' in title) or (isinstance(staff, list) and len(staff) > 0),
            'aid': v.get('aid', 0),
        })

    total = int(pageinfo.get('count') or 0)
    if page == 1 and total == 0 and not items:
        # 接口 code=0 但一条都没有：UID 不存在 / 没公开投稿。
        # 以前这种情况会返回空列表，前端显示「获取完成 0 个」，等于骗人。
        raise BiliError('UID %s 没有公开投稿（或该用户不存在）' % mid, kind='not_found')
    got = (page - 1) * ps + len(items)
    has_more = bool(items) and (got < total if total else len(items) >= ps)
    return {'items': items, 'page': page, 'ps': ps, 'total': total, 'has_more': has_more}


def fetch_up_videos(mid: str, cookie_str: str = '', max_pages: int = None,
                    progress_callback=None) -> list:
    """一次拉完某 UP 的全部投稿（逐页调用 fetch_up_page）。

    出错直接抛 BiliError —— 调用方不能再把失败当成「没有视频」。
    """
    videos = []
    page = 1
    while True:
        if max_pages and page > max_pages:
            break
        data = fetch_up_page(mid, cookie_str, page=page, ps=30)
        for v in data['items']:
            videos.append({'bvid': v['bvid'], 'title': v['title'],
                           'length': v['length'], 'is_coop': v['is_coop']})
        if progress_callback:
            progress_callback(len(videos), page)
        if not data['has_more']:
            break
        page += 1
        time.sleep(0.5)  # 限流：B 站对 arc/search 有频率限制
    return videos


def fetch_user_info_by_mid(mid: str, cookie_str: str = '') -> dict:
    """按 mid 取 UP 主名字/头像（WBI 签名 /x/space/wbi/acc/info，失败抛 BiliError）。"""
    h = dict(_JSON_HEADERS)
    if cookie_str:
        h['Cookie'] = cookie_str
    img_key, sub_key = _getWbiKeys(cookie_str)
    signed = _encWbi({'mid': str(mid)}, img_key, sub_key)
    j = http.get_json('https://api.bilibili.com/x/space/wbi/acc/info?%s' % urlencode(signed),
                           headers=h, timeout=10, what='UP 主信息 /x/space/wbi/acc/info')
    d = j.get('data') or {}
    return {'name': d.get('name', ''), 'face': d.get('face', ''), 'mid': str(d.get('mid', mid))}


# ============================================================
# 下载
# ============================================================
def resolve_ffmpeg() -> str:
    """找 ffmpeg：imageio-ffmpeg -> DFL_FFMPEG -> PATH。找不到就抛 BiliError。"""
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).is_file():
            return exe
    except Exception:
        pass
    env = os.environ.get('DFL_FFMPEG', '').strip()
    if env and Path(env).is_file():
        return env
    which = shutil.which('ffmpeg')
    if which:
        return which
    raise BiliError('ffmpeg 不可用：装 imageio-ffmpeg、设置 DFL_FFMPEG，或把 ffmpeg 放进 PATH',
                    kind='ffmpeg')


def _stream_url(stream: dict) -> str:
    for k in ('baseUrl', 'base_url', 'url'):
        if stream.get(k):
            return stream[k]
    return ''


# 每条流最多展开几个 backupUrl。
#
#   B 站在 dash 里给一条流配十几个 backupUrl，全是同一个文件的镜像（不同 CDN 节点）。
#   全部展开的话，一个 4K 视频 3 种编码 × 18 个地址 = 54 个候选 —— 日志里
#   「候选地址=54/9」就是这么来的。但真正能用的往往只有一两个，其余是
#   mcdn 404 和 upos-sz-mirror* 的稳定超时，串行试它们纯属浪费时间。
#
#   取前 3 个：足够应付「主节点挂了换镜像」，又不至于让列表膨胀。
#   故意不取 1 —— 实测出现过 baseUrl 404、第二个 backupUrl 才通的情况。
#
#   实测再往下砍到 2：4.0 的参考实现是「只取 baseUrl 一次 GET，失败就 return False」
#   （core/biliauth/video_api.py:248），所以它从不卡住。我们要保留换地址的能力,
#   但不需要 3 个镜像 —— baseUrl + 2 个 backup 已经能覆盖常见情况。
_BACKUP_PER_STREAM = 2


def _stream_urls(stream: dict, limit_backups: int = None) -> list:
    """一条流的候选地址：主地址 + 前 N 个 backupUrl（默认 3）。

    mcdn / PCDN 节点经常 404（跨网、代理、节点下线），必须能换地址重试，
    否则就会把「这个节点挂了」错报成「下载失败」。但也不能把十几个镜像全排上，
    见 _BACKUP_PER_STREAM 的说明。
    """
    if limit_backups is None:
        limit_backups = _BACKUP_PER_STREAM
    out = []
    for k in ('baseUrl', 'base_url', 'url'):
        if stream.get(k):
            out.append(stream[k])
    _nb = 0
    for k in ('backupUrl', 'backup_url'):
        for u in (stream.get(k) or []):
            if u:
                if _nb >= limit_backups:
                    break
                out.append(u)
                _nb += 1
    seen = set()
    uniq = []
    for u in out:
        if u not in seen:
            seen.add(u)
            uniq.append(u)
    return uniq


_CODEC_PREF = {'avc': 4, 'hev': 3, 'hvc': 3, 'av01': 2}


def _stream_score(s: dict):
    """画质优先，其次编码（avc 兼容性最好），再次带宽，最后躲开 mcdn 节点。"""
    codec = (s.get('codecs') or '').lower()
    pref = 0
    for c, p in _CODEC_PREF.items():
        if codec.startswith(c):
            pref = p
            break
    host = (_stream_url(s).split('/')[2] if _stream_url(s) else '')
    stable = 0 if 'mcdn.bilivideo' in host else 1
    return (int(s.get('id') or 0), pref, stable, int(s.get('bandwidth') or 0))


def _rank_streams(streams, qn: int, only_top: bool = True) -> list:
    """返回按优先级排好序的候选流。

    ★ only_top=True（默认）只保留**最高画质那一档**。

      原来 `id <= qn` 会把所有不高于目标画质的流全收进来 —— 一个 4K 视频的 dash
      里通常有 120(4K) / 116(1080P60) / 80(1080P) / 64(720P) / 32(480P) / 16(360P)
      六档，每档又有 avc/hev/av01 三种编码，合计 18 条流。每条流再展开 baseUrl +
      3 个 backupUrl，就是日志里那个「候选地址=54/9」。

      这 54 个里有 51 个是**低画质**的等价镜像，试它们只在两种情况下有意义：
      高画质全挂了（那是真没辙，降级总比下不到强），或者用户本来就要低画质
      （那 qn 本身就低，最高档就是他要的）。

      所以只留最高档：18 条 → 3 条（三种编码），54 个地址 → 9 个。
      试错量降 6 倍，而且**不会静默降级**——以前最高档的节点失败后会悄悄换成
      720P 的流，下完才发现画质不对。

    only_top=False 保留旧的「全档排序」行为，给以后需要降级兜底的地方用。
    """
    cands = [s for s in (streams or []) if _stream_url(s)]
    if not cands:
        return []
    capped = [s for s in cands if int(s.get('id') or 0) <= qn] or cands
    if only_top:
        top = max(int(s.get('id') or 0) for s in capped)
        capped = [s for s in capped if int(s.get('id') or 0) == top]
    # 保留最高画质的**所有编码**（avc / hev / av01）。
    #
    #   试过只留排序第一的那条（实测 avc 排最前），结果 3 个地址全是坏的：
    #     HTTP 502（mcdn） / ReadTimeout（upos-sz-mirrorhwo1） / ReadTimeout（hw）
    #   而之前能用的 upos-sz-mirrorcoso1 在**别的编码**的流上，被砍掉了。
    #   B 站不同编码的流走不同的转码集群，节点池不一样 —— 只试一种编码等于把
    #   自己关进一个可能整批挂掉的子集里。
    #
    #   所以按编码保留 3 条流（3 × (1 base + 2 backup) = 9 个地址），
    #   靠下面的并发试探压掉等待时间，而不是靠砍候选。
    return sorted(capped, key=_stream_score, reverse=True)


def _pick_stream(streams, qn: int) -> dict:
    ranked = _rank_streams(streams, qn)
    return ranked[0] if ranked else {}


class _Aborted(Exception):
    """progress_callback 返回 False：用户取消。"""


# ----------------------------------------------------------------
# 坏节点黑名单（按 host，带 TTL）
#
#   实测 4K 那次（qn=120，候选地址 54 个）里：
#     upos-sz-mirrorhwo1.bilivideo.com   ReadTimeout
#     upos-sz-mirrorhw.bilivideo.com     ReadTimeout
#     xy221x178x103x75xy.mcdn.bilivideo.cn  HTTP 404
#   upos-sz-mirror* 这一串是**稳定**超时的，不是偶发。54 个候选里如果夹着
#   十几个这种节点，每个都要等满连接/读取超时才换下一个，4K 下一个视频能拖到
#   95 秒以上。记住它们、下次直接跳过，能省掉这串无效等待。
#
# ★ 只记**网络层**失败（超时 / 连不上）。HTTP 404 不记 ——
#   404 是「这个节点上没有这个文件」，同一个 host 上的另一个视频可能好好的，
#   拉黑整个 host 会误伤。
#
# TTL 10 分钟：B 站的节点是动态分配的，过一阵可能就好了，不能永久拉黑。
# 只在本次进程内有效，不落盘。
_BAD_HOSTS = {}          # host -> 过期时间戳
_BAD_TTL = 600.0


def _host_of(url: str) -> str:
    try:
        from urllib.parse import urlparse
        return urlparse(url).netloc or ''
    except Exception:
        return ''


def _is_bad_host(url: str) -> bool:
    h = _host_of(url)
    if not h:
        return False
    exp = _BAD_HOSTS.get(h)
    if exp is None:
        return False
    if time.time() >= exp:
        _BAD_HOSTS.pop(h, None)
        return False
    return True


def _mark_bad_host(url: str, why: str):
    h = _host_of(url)
    if not h:
        return
    if h not in _BAD_HOSTS:
        print('[bili] 拉黑节点 %s（%s），%.0f 分钟内不再尝试' % (h, why, _BAD_TTL / 60),
              flush=True)
    _BAD_HOSTS[h] = time.time() + _BAD_TTL


# 「上次下成功过的 host」——用来把候选地址里大概率能用的排到前面。
#
#   为什么不做「并发探测所有地址再按速度排序」：试过，不能用。54 个并发 GET
#   会触发 B 站限速，探测之后的正式下载拿到被降级的流（4K 应该 278 MB，
#   实际只写进 17.80 MB，比 480P 的 34.93 MB 还小）。那是灾难性的副作用 ——
#   为了省几秒把画质弄丢了。
#
#   这里改成纯本地的记录：下成功一次就记下 host，下次排序时它优先。零网络开销、
#   无副作用，而且越用越准。TTL 30 分钟（节点池相对稳定，但也不能记太久）。
_GOOD_HOSTS = {}         # host -> 最后成功时间戳
_GOOD_TTL = 1800.0


def _mark_good_host(url: str):
    h = _host_of(url)
    if h:
        _GOOD_HOSTS[h] = time.time()


def _rank_by_good_host(urls):
    """把「上次成功过的 host」排到前面，其余保持原顺序。

    只调换顺序，不删不减 —— 排序是纯本地的，不会引起任何网络请求。
    """
    if len(urls) <= 1 or not _GOOD_HOSTS:
        return list(urls)
    now = time.time()
    for h, t in list(_GOOD_HOSTS.items()):
        if now - t > _GOOD_TTL:
            _GOOD_HOSTS.pop(h, None)
    if not _GOOD_HOSTS:
        return list(urls)

    def key(item):
        i, u = item
        return (0 if _host_of(u) in _GOOD_HOSTS else 1, i)

    ranked = [u for _, u in sorted(enumerate(urls), key=key)]
    moved = sum(1 for i, u in enumerate(ranked) if u != urls[i])
    if moved:
        print('[bili] 按历史成功节点重排，%d 个地址换了位置' % moved, flush=True)
    return ranked


def _probe_one(url: str, cookie_str: str, timeout=(4, 8)):
    """探一个地址能不能真下：GET 拿 64 KB 就断开，返回 (url, 耗时)；不行返回 None。

    ★ 为什么不用 HEAD：部分 CDN 对 HEAD 回 405/501，但 GET 是好使的 —— 那会
      把能用的节点误判成坏的。只读第一个 chunk 最接近真实情况。
    64 KB × 54 个候选 ≈ 3.4 MB，探一遍的流量代价可以忽略。
    """
    t0 = time.time()
    try:
        # ★ 探测超时不能压得太短。实测 (2,3) 时 54 个候选**全部**判死，
        #   而其中确实有能用的 —— B 站节点光建连接就要 2 秒上下，3 秒读不到
        #   64 KB 很正常。那次的后果是探测白花 7 秒、之后还得串行重试，
        #   总耗时从 88s 涨到 102s，比不探测还糟。
        #   现在给 (4,8)：并发把 54 个一起探，最坏 8 秒出结果，能用的立即命中。
        resp = http.request('GET', url, headers={'Cookie': cookie_str},
                                 timeout=timeout, stream=True)
    except Exception:
        return None
    try:
        if resp.status_code not in (200, 206):
            return None
        chunk = next(resp.iter_content(64 * 1024), None)
        if not chunk:
            return None
        return (url, time.time() - t0)
    except Exception:
        return None
    finally:
        try:
            resp.close()
        except Exception:
            pass


def _probe_and_rank(urls, cookie_str: str, on_stage=None, workers: int = 64):
    """并发探测所有候选，能下的一批按响应快慢排前面；探不通的排到最后。

    为什么必须这么做：dash 的候选地址有几十个（实测 4K 是 54 个），而里面能用的
    往往只有几个，其余是 mcdn 404 和 upos-sz-mirror* 的稳定超时。串行试的话
    用户看到的就是「地址 4/54 连不上，换下一个」一路刷过去，前十几秒全在等死节点。
    并发探一遍只要 3~5 秒，之后直接命中能用的那个。

    探不通的**不丢掉** —— 探测用的超时只有 3/5 秒，比正式下载的 10/30 秒短得多，
    慢节点可能只是没在探测窗口内回来。所以把它们按原顺序追加在后面兜底。
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed
    if len(urls) <= 1:
        return list(urls)
    if on_stage:
        on_stage('探测 %d 个候选地址…' % len(urls))
    ok = []
    with ThreadPoolExecutor(max_workers=min(workers, len(urls))) as ex:
        futs = {ex.submit(_probe_one, u, cookie_str): u for u in urls}
        for f in as_completed(futs):
            try:
                r = f.result()
            except Exception:
                r = None
            if r:
                ok.append(r)
    ok.sort(key=lambda x: x[1])          # 响应快的排前面
    good = [u for u, _ in ok]
    good_set = set(good)
    rest = [u for u in urls if u not in good_set]
    print('[bili] 探测结果：%d/%d 个地址可用%s'
          % (len(good), len(urls),
             ('，最快的来自 ' + _host_of(good[0])) if good else ''), flush=True)
    if not good:
        # 一个都没探通：说明这轮探测没起作用（节点都慢，或者探测窗口太短）。
        # 直接按原顺序重试，别让「探测」这件事本身变成额外开销。
        print('[bili] 探测全失败，按原顺序直接试', flush=True)
        if on_stage:
            on_stage('探测没结果，直接按原顺序试')
        return list(urls)
    if on_stage:
        on_stage('探测完成：%d/%d 个可用' % (len(good), len(urls)))
    return good + rest


def _race_first_alive(urls, cookie_str: str, on_stage=None, n: int = 4):
    """并发抢首个可用地址：前 n 个同时连接，谁先能读到数据谁就排最前。

    ★ 只并发 n 个（默认 4），不是全部。

      之前对 54 个地址做过全并发探测，出了两个问题：
        1. timeout=(2,3) 太短，54 个全判死，白花 7 秒还得串行重试
        2. 放宽到 (4,8) 后能探出结果了，但 54 个并发触发了 B 站限速，
           之后的正式下载拿到被降级的流（4K 只写进 17.80 MB）

      现在只并发 n=4（对应 3~4 条流的第一个地址），连接数和正常播放器起播时
      是一个量级，不会触发风控。目标也不是「探测全部」，而是「尽快知道第一个
      能用的在哪」，好把用户等待从「串行等满超时」压到「并发等一次超时」。

    返回：能用的（按响应快慢）+ 没探通的（按原顺序）+ 没参与探测的（原样）。
    """
    if len(urls) <= 1:
        return list(urls)
    head = list(urls[:n])
    tail = list(urls[n:])
    from concurrent.futures import ThreadPoolExecutor, as_completed
    if on_stage:
        on_stage('并发试探 %d 个地址…' % len(head))
    alive = []
    try:
        with ThreadPoolExecutor(max_workers=len(head)) as ex:
            futs = {ex.submit(_probe_one, u, cookie_str, (5, 15)): u for u in head}
            for f in as_completed(futs):
                try:
                    r = f.result()
                except Exception:
                    r = None
                if r:
                    alive.append(r)
    except Exception as e:
        print('[bili] 并发试探出错（忽略，按原顺序继续）: %s' % str(e)[:100], flush=True)
        return list(urls)
    if not alive:
        print('[bili] 前 %d 个地址并发试探全部失败，按原顺序串行继续' % len(head), flush=True)
        if on_stage:
            on_stage('前 %d 个都不通，继续逐个试' % len(head))
        return list(urls)
    alive.sort(key=lambda x: x[1])
    good = [u for u, _ in alive]
    gs = set(good)
    dead = [u for u in head if u not in gs]
    print('[bili] 并发试探：%d/%d 可用，最快来自 %s'
          % (len(good), len(head), _host_of(good[0])), flush=True)
    if on_stage:
        on_stage('已连上 %s' % _host_of(good[0]))
    return good + dead + tail


def _download_stream(urls, path: Path, cookie_str: str, on_bytes, on_stage=None) -> int:
    """按候选地址依次尝试下载；on_bytes(got, total) 返回 False 表示取消。

    mcdn 节点 404/断流是常态，所以这里不是「一条地址失败就整体失败」，
    而是换下一个地址（含 backupUrl、同画质不同节点的流）继续。
    """
    # 先把已知坏节点剔掉。全被剔掉时保留原列表 —— 黑名单可能已经过时（TTL 到了
    # 但还没被清理），宁可再试一次也不能让候选变成空的。
    _all = list(urls)
    _good = [u for u in _all if not _is_bad_host(u)]
    _skipped = len(_all) - len(_good)
    if _skipped and not _good:
        print('[bili] %d 个候选全在黑名单里，忽略黑名单重试' % _skipped, flush=True)
        _good = _all
        _skipped = 0
    elif _skipped:
        print('[bili] 跳过 %d 个已知坏节点（黑名单）' % _skipped, flush=True)
        if on_stage:
            on_stage('跳过 %d 个已知坏节点' % _skipped)
    urls = _good

    # ★ 曾经在这里做过「并发 GET 探测 54 个地址、按响应速度排序」，结果不能用：
    #   54 个并发 GET 触发了 B 站限速，探测之后的正式下载拿到被降级的流 ——
    #   4K 应该 278 MB，实际只写进 17.80 MB（比 480P 的 34.93 MB 还小）。
    #   而且 (2,3) 秒的探测窗口探不出慢节点，54 个全判死，白花 7 秒后还得串行重试。
    #
    #   改成记住「上次成功过的 host」，只做本地排序 —— 零网络开销、无副作用，
    #   而且越用越准（B 站的节点池相对稳定，同一个 host 下次大概率还是通的）。
    urls = _rank_by_good_host(urls)

    # ★ 并发抢首个可用：对**每个流的第一个地址**同时发起连接，谁先连上就用谁。
    #
    #   这里只并发 3~4 个（每个流一条），不是之前那个 54 并发 —— 那次触发了
    #   B 站限速，探测之后的正式下载拿到被降级的流（4K 只写进 17.80 MB）。
    #   3 个并发跟正常播放器起播时的连接数是一个量级，不会触发风控。
    #
    #   为什么值得做：串行试的时候，第一个节点挂掉要等满 (5,15) 超时才开始试第二
    #   个。实测轮 1 花了 64 秒才失败，用户看到的就是「等了半天」。并发之后最坏
    #   15 秒就知道有没有能用的。
    urls = _race_first_alive(urls, cookie_str, on_stage=on_stage)

    last = None
    n = len(urls)
    for i, url in enumerate(urls, 1):
        # ★ 超时拆成 (连接, 读取)，而且都收紧。
        #
        #   原来是一个 120。requests 的单个 timeout 同时用作连接和**两次 recv 之间**
        #   的间隔上限 —— 不是总时长。B 站的 mcdn 节点常常「连上了但几乎不吐数据」，
        #   每 100 秒挤一个包就永远不超时。而 dash 的候选地址可以有 54 个（4K/1080P60
        #   会更多），串行试一遍能拖成十几分钟，用户看到的就是「0% / 0.0 MB/s 不动」。
        #
        #   实测那份 54 候选的任务：能用的地址只有一个，前两个 404 秒回，之后就是长
        #   沉默。把连接压到 10s、读取压到 30s，慢节点最多耗 40 秒就被淘汰。
        #
        #   注意不用 BiliError 之外的异常类型判断：http.request 会把网络层升成
        #   BiliError(kind='network')，超时也在里面。
        try:
            # ★ 超时对齐 4.0 的体感：4.0 是「取 video[0].baseUrl 一次 GET，失败就
            #   返回 False 让用户重试」，所以从不卡住。我们这边有 9 个候选，如果每个
            #   都等满 40 秒，最坏 6 分钟 —— 用户看到的就是「地址 1/9 连不上」干等。
            #   压到 (5, 15)：建连 5 秒够快，读取 15 秒对慢速节点也还算宽容。
            #   9 个全废最坏 3 分钟，但正常情况下第 1~3 个就通了。
            resp = http.request('GET', url, headers={'Cookie': cookie_str},
                                     timeout=(5, 15), stream=True)
        except BiliError as e:
            last = e
            print('[bili] 地址 %d/%d 失败（%s），换下一个' % (i, n, e), flush=True)
            # kind='network' 才是超时 / 连不上 —— 这类才拉黑。
            # 其它（api / risk_control / not_logged_in）是业务层面的，跟节点无关。
            if getattr(e, 'kind', '') == 'network':
                _mark_bad_host(url, 'network')
            if on_stage:
                on_stage('地址 %d/%d 连不上，换下一个' % (i, n))
            continue
        if resp.status_code not in (200, 206):
            last = BiliError('媒体流返回 HTTP %d（%s）'
                             % (resp.status_code, url.split('/')[2]),
                             kind='api', http_status=resp.status_code)
            resp.close()
            print('[bili] 地址 %d/%d HTTP %d（%s），换下一个'
                  % (i, n, resp.status_code, url.split('/')[2]), flush=True)
            if on_stage:
                on_stage('地址 %d/%d 返回 %d，换下一个' % (i, n, resp.status_code))
            continue
        total = int(resp.headers.get('Content-Length') or 0)
        got = 0
        try:
            with open(str(path), 'wb') as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    f.write(chunk)
                    got += len(chunk)
                    if on_bytes and on_bytes(got, total) is False:
                        raise _Aborted()
            # 完整下完这一条 = 这个 host 是好的，下次优先用它。
            # 只在真正写满之后记，半途断流的走上面的 except 分支，不会误记。
            _mark_good_host(url)
            return got
        except _Aborted:
            raise
        except Exception as e:            # 断流 / 超时：换地址重试
            last = BiliError('下载中断：%s' % e, kind='network')
            print('[bili] 下载中断（%s），换下一个地址' % e, flush=True)
            # 下到一半断流，说明这个节点撑不住，也拉黑。
            _mark_bad_host(url, '断流')
            if on_stage:
                on_stage('地址 %d/%d 下载中断，换下一个' % (i, n))
            continue
        finally:
            resp.close()
    raise last or BiliError('没有任何可用的媒体地址', kind='api')


def _merge_av(ffmpeg: str, v_path: Path, a_path: Path, out_path: Path) -> bool:
    """ffmpeg 合流；先 copy 音轨，不行再转 aac。成功要求退出码 0 且文件非空。"""
    attempts = (
        ['-c:v', 'copy', '-c:a', 'copy'],
        ['-c:v', 'copy', '-c:a', 'aac', '-strict', 'experimental'],
    )
    for extra in attempts:
        cmd = [ffmpeg, '-y', '-loglevel', 'error', '-i', str(v_path), '-i', str(a_path)]
        cmd += extra + ['-shortest', str(out_path)]
        try:
            r = subprocess.run(cmd, capture_output=True, timeout=600)
        except Exception as e:
            print('[bili] ffmpeg 调用失败: %s' % e, flush=True)
            continue
        if r.returncode == 0 and out_path.exists() and out_path.stat().st_size > 0:
            return True
        err = (r.stderr or b'').decode('utf-8', 'ignore').strip().splitlines()
        print('[bili] ffmpeg 合流失败（%s）: %s' % (' '.join(extra), err[-1] if err else ''),
              flush=True)
    return False


def _safe_name(name: str, limit: int = 80) -> str:
    name = re.sub(r'[\\/:*?"<>|\r\n\t]', '', name or '').strip()
    return name[:limit] or 'video'


def download_single_video(bvid: str, cookie_str: str, output_dir: str,
                          progress_callback=None, ffmpeg_path: str = None,
                          qn: int = 120) -> str:
    """按 BVID 真下一条视频，返回落盘的 mp4 路径。

    失败抛 BiliError；progress_callback(fraction, speed_mbps, stage) 返回 False 表示取消，
    此时抛 _Aborted（调用方按取消处理）。
    """
    bvid = str(bvid or '').strip()
    if not re.fullmatch(r'BV[0-9A-Za-z]{10}', bvid):
        raise BiliError('bvid 格式不对：%r' % bvid, kind='bad_request')

    ffmpeg = ffmpeg_path or resolve_ffmpeg()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    h = {'Cookie': cookie_str} if cookie_str else {}

    info = http.get_json('%s?bvid=%s' % (VIEW_URL, bvid), headers=h, timeout=15,
                              what='视频信息 /x/web-interface/view (%s)' % bvid)
    data = info.get('data') or {}
    title = _safe_name(data.get('title') or bvid)
    cid = str(data.get('cid') or ((data.get('pages') or [{}])[0].get('cid') or 0))
    if not cid or cid == '0':
        raise BiliError('视频信息里没有 cid（%s）' % bvid, kind='api')

    img_key, sub_key = _getWbiKeys(cookie_str)
    play_params = _encWbi({'bvid': bvid, 'cid': cid, 'qn': qn, 'fnval': 4048,
                           'fnver': 0, 'fourk': 1}, img_key, sub_key)
    play = http.get_json('%s?%s' % (PLAYURL_URL, urlencode(play_params)),
                              headers=h, timeout=15,
                              what='播放地址 /x/player/wbi/playurl (%s)' % bvid)
    pdata = play.get('data') or {}

    video_urls = []
    audio_urls = []
    quality = 0
    if pdata.get('dash'):
        v_ranked = _rank_streams(pdata['dash'].get('video'), qn)
        a_ranked = _rank_streams(pdata['dash'].get('audio'), 9999)
        for s in v_ranked:
            video_urls.extend(_stream_urls(s))
        for s in a_ranked:
            audio_urls.extend(_stream_urls(s))
        quality = int(v_ranked[0].get('id') or 0) if v_ranked else 0
    elif pdata.get('durl'):
        video_urls = [d.get('url', '') for d in pdata['durl'] if d.get('url')]
        quality = int(pdata.get('quality') or 0)
    video_urls = [u for u in video_urls if u]
    audio_urls = [u for u in audio_urls if u]
    if not video_urls:
        raise BiliError('playurl 没给可用的视频流（%s）：可能需要大会员 / 版权 / 地区限制' % bvid,
                        kind='api')

    m_path = out / ('%s_%s.mp4' % (bvid, title))
    v_path = m_path.with_name(m_path.stem + '.video.m4s')
    a_path = m_path.with_name(m_path.stem + '.audio.m4s')
    print('[bili] 下载 %s cid=%s qn=%d 实际画质=%d dash=%s 音轨=%s 候选地址=%d/%d'
          % (bvid, cid, qn, quality, bool(pdata.get('dash')), bool(audio_urls),
             len(video_urls), len(audio_urls)), flush=True)

    total = 0
    for u in (video_urls[:1] + audio_urls[:1]):
        try:
            head = http.request('HEAD', u, headers={'Cookie': cookie_str}, timeout=10)
            total += int(head.headers.get('Content-Length') or 0)
        except BiliError:
            pass

    state = {'done_before': 0, 'started': time.time()}

    def on_bytes(got, size):
        if not progress_callback:
            return True
        whole = total if total > 0 else max(size, 1)
        frac = min(0.98, (state['done_before'] + got) / max(whole, 1))
        speed = got / (1024 * 1024 * max(time.time() - state['started'], 0.01))
        stage = 'downloading_audio' if state['done_before'] else 'downloading_video'
        return progress_callback(frac, speed, stage)

    def on_stage(msg):
        """换候选地址时也要给前端一个信号。

        没有它的话，在命中第一个能用的地址之前，UI 上一直是「0% / 0.0 MB/s」——
        而 dash 的候选地址可以有 54 个，串行试一遍要好几分钟，看起来就是卡死。
        这里沿用当前进度，只更新 stage 文本，前端会显示「地址 3/54 返回 404，换下一个」。
        """
        if not progress_callback:
            return
        whole = total if total > 0 else 1
        frac = min(0.98, state['done_before'] / max(whole, 1))
        progress_callback(frac, 0.0, msg)

    try:
        _download_stream(video_urls, v_path, cookie_str, on_bytes, on_stage)
        if audio_urls:
            state['done_before'] = v_path.stat().st_size
            state['started'] = time.time()
            _download_stream(audio_urls, a_path, cookie_str, on_bytes, on_stage)
    except (_Aborted, BiliError):
        _cleanup_temp(v_path, a_path)
        raise

    if not v_path.exists() or v_path.stat().st_size == 0:
        _cleanup_temp(v_path, a_path)
        raise BiliError('视频流下载后是空文件（%s）' % bvid, kind='api')

    if audio_urls and a_path.exists() and a_path.stat().st_size > 0:
        if progress_callback:
            progress_callback(0.99, 0, 'merging')
        if _merge_av(ffmpeg, v_path, a_path, m_path):
            v_path.unlink(missing_ok=True)
            a_path.unlink(missing_ok=True)
        else:
            # 合流失败：保留纯视频，明确告警，绝不假装成功
            if m_path.exists():
                m_path.unlink()
            v_path.replace(m_path)
            a_path.unlink(missing_ok=True)
            print('[bili] 警告：%s 音轨合并失败，已保留无声视频 %s' % (bvid, m_path), flush=True)
    else:
        v_path.replace(m_path)
        print('[bili] 警告：%s 没有下到音轨，输出为无声视频 %s' % (bvid, m_path), flush=True)

    if progress_callback:
        progress_callback(1.0, 0, 'done')
    return str(m_path)


def _cleanup_temp(*paths):
    """Remove partial download files on abort."""
    for p in paths:
        try:
            if p and Path(p).exists():
                Path(p).unlink()
        except Exception:
            pass
