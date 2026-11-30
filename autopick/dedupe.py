# -*- coding: utf-8 -*-
"""感知哈希与相似图去重（接口见 docs/CONTRACT.md 3.3）。

模块职责
--------
1. :func:`compute_hash`：计算 dHash 感知指纹（默认 64 位十六进制字符串）。
2. :func:`hamming`：比较两个十六进制指纹的汉明距离。
3. :func:`group_records`：把相似图聚成组（长度 1 的组也返回）。
4. :func:`resolve_duplicates`：组内择优，其余标记为 ``duplicate``。

主算法（为什么不是 O(n^2) 暴力两两比较）
----------------------------------------
``group_records`` 先用**哈希分段桶（banding）** 生成候选对，再用并查集合并：

- 把指纹的 ``nbits`` 位切成 ``k = min(nbits, 最大阈值 + 1)`` 段；
- 由鸽巢原理：若两张图汉明距离 ``<= 最大阈值``，则它们至少有一段完全相同；
- 因此只需在「某一段值相同」的桶内比较，候选对数量远小于 ``n*(n-1)/2``；
- 候选对再叠加尺寸比、拍摄时间窗做精确判定；
- 最后再做一道 **16x16 灰度指纹二次校验**：计算两个指纹的 RMSE 与整体平均
  亮度差，RMSE > 28 或平均亮度差 > 30 判定“不重复”。dHash 对纯色 / 低细节图
  会退化（白图与黑图都是全 0 哈希），指纹二次校验专门排除这类碰撞；任一记录
  缺 fingerprint 时退回纯 hash 判据（兼容旧缓存 / 单文件场景）。

复杂度：
- ``compute_hash``：O(size^2)（默认 64 次相邻比较），与原始分辨率无关（先缩放）；
- ``group_records``：设段数 k（默认 11 段，因阈值 8 + 时间加分 2），
  候选对生成近似 ``O(n*k)`` 的桶构造 + 桶内比较。随机指纹下桶内规模约
  ``n / 2^(nbits/k)``，实测 1000 张候选对约 11.7 万（暴力需 49.95 万，约 23%），
  5000 张约 293 万（暴力需 1249.75 万，约 23%）；桶内校验用 numpy
  ``bitwise_count`` 批量计算，实测 1000 张约 0.03s、5000 张约 0.1s；
  最坏情况（所有指纹落在同一桶）会退化为 O(n^2)，但真实照片不会出现；
- ``resolve_duplicates``：O(总记录数)。
"""
from __future__ import annotations

from typing import Any, Iterator, Sequence

import numpy as np
from PIL import Image

from .config import Config
from .models import ImageRecord

#: 拍摄时间落在窗口内时，允许把哈希阈值放宽的额外位数（“时间加分”）。
_TIME_BONUS_BITS = 2

#: dHash 缩放使用的重采样滤镜。BILINEAR 对轻微亮度/噪点扰动更稳（实测合成图相似对
#: 距离更小），不同图仍能保持足够距离。
_RESAMPLE = Image.Resampling.BILINEAR if hasattr(Image, "Resampling") else Image.BILINEAR

#: 尺寸比低于该值视为“不同取景/裁剪”，不合并。
_MIN_SIZE_RATIO = 0.5

#: ---- 去重严格程度三档（`cfg.dedupe_mode`）----
#: conservative：只并「几乎一模一样」的（汉明距离 <=4 位、指纹 RMSE <=12），
#:               不合并曝光/白平衡变体。适合「每张都想自己看一遍」的场景。
#: balanced（默认）：汉明距离 <= 阈值 + 曝光变体结构兜底（当前行为）。
#: aggressive：阈值再放宽 4 位，曝光/对比度变体的容差也放大。适合「连拍几百张
#:             只想留最好的那张」。
_CONSERVATIVE_MAX_BITS = 4
_CONSERVATIVE_RMSE_MAX = 12.0
_CONSERVATIVE_MEAN_DIFF_MAX = 12.0
_AGGRESSIVE_EXTRA_BITS = 4
_AGGRESSIVE_RMSE_HARD_MAX = 150.0

#: 16x16 灰度指纹（二次校验）参数：行优先展平后长度 256，取值 0-255。
_FP_SIDE = 16
_FP_LEN = _FP_SIDE * _FP_SIDE

#: 二次校验阈值：RMSE 或平均亮度差超过阈值即判定“不重复”。
_FP_RMSE_MAX = 28.0
_FP_MEAN_DIFF_MAX = 30.0

#: 曝光/对比度/白平衡变体判定：把两枚指纹各自 z-score 归一化后比较结构。
#: 同一张图调亮调暗、加对比度、偏色后，结构几乎不变（norm_rmse 很小、corr 接近 1），
#: 而 RMSE 会随整体亮度变化而超限；用归一化指标能把这类“同图不同曝光”归回一组。
_FP_NORM_RMSE_MAX = 0.35
_FP_CORR_MIN = 0.90

#: 指纹标准差低于该值视为纯色/极低细节，没有可靠结构可比，退回原地 RMSE 判据。
_FP_FLAT_STD = 8.0

#: 结构冲突：相关系数低于该值且 RMSE 超过下值时视为不同图。
#: 用于防止纹理被平均后端均趋近灰、RMSE 很小的随机噪点图被误合并。
_FP_CONFLICT_CORR = 0.5
_FP_CONFLICT_RMSE = 1.0

#: 曝光变体判定的 RMSE 硬上限：超过即视为不同取景，即使结构碰巧相似也不合并。
_FP_RMSE_HARD_MAX = 120.0

#: 结构兜底：汉明距离略超阈值（最多超这么多位）但结构高度一致时仍判重复。
#: 大幅提亮/压暗会让 dHash 的方向位翻转（实测亮度 ×1.35 距离冲到 11），
#: 但这仍是同一张图——用手指纹的 z-score 结构相似度把它捞回来。
_FP_STRUCT_EXTRA_BITS = 8
_FP_STRONG_CORR = 0.95
_FP_STRONG_NORM_RMSE = 0.30

#: 默认哈希位宽（8x8=64 位）。
_DEFAULT_SIZE = 8

#: numpy 是否支持 ``bitwise_count``（numpy>=2.0）；不支持时桶内退回纯 Python 校验。
_HAS_NP_BITCOUNT = hasattr(np, "bitwise_count")

#: numpy 批量校验时每次处理的行数（限制最坏情况内存）。
_PAIR_CHUNK = 128

#: 桶内成员数达到该值才用 numpy 批量算（小桶用纯 Python 更快）。
_NP_MIN_BUCKET = 8

#: ---- 组内色偏离群（连拍择优防偏色）----
#: 连拍几秒内相机的自动白平衡几乎不变，所以同一相似组里多数帧的 R/G、B/G
#: 应该很接近；明显偏离中位数的那张多半是白平衡失误（或后期改过色）。
#: 单张图不判断——单张分不清「白平衡错」和「场景本来就暖」（日落、蓝调）。
#: 只惩罚分数，不直接排除：整组都偏色时中位数也偏，不会误伤。
_CAST_OUTLIER_DEV = 0.12      # R/G 或 B/G 偏离组内中位数超过该值算离群
_CAST_OUTLIER_GAIN = 12.0     # 每偏离 1.0 扣多少分
_CAST_OUTLIER_MAX = 6.0       # 单张最多扣多少分


# --------------------------------------------------------------------------- #
# 指纹计算与距离
# --------------------------------------------------------------------------- #
def compute_hash(img: "Image.Image", size: int = _DEFAULT_SIZE) -> str:
    """计算 dHash 感知指纹。

    参数：
        img：PIL 图片（RGB / L 均可，内部统一转灰度）。
        size：网格边长；返回 ``size*size`` 位哈希，用十六进制字符串表示
            （默认 8 => 64 位 => 16 个 hex 字符）。

    返回：
        定长小写十六进制字符串；位数不是 4 的倍数时向上取整补位。

    异常：
        ``size <= 0`` 或 img 不是 PIL 图片时抛 ``ValueError`` / ``TypeError``。
    """
    try:
        size = int(size)
    except (TypeError, ValueError) as exc:  # noqa: TRY003 - 参数错误直接抛
        raise ValueError(f"size 必须是正整数，收到：{size!r}") from exc
    if size <= 0:
        raise ValueError(f"size 必须是正整数，收到：{size}")

    # 灰度 -> 缩到 (size+1, size)：每行有 size 对相邻像素
    gray = img.convert("L").resize((size + 1, size), _RESAMPLE)
    arr = np.asarray(gray, dtype=np.int16)
    # 相邻列比较：左 > 右 记 1，否则记 0（dHash 标准做法）
    diffs = arr[:, 1:] > arr[:, :-1]
    value = 0
    for bit in diffs.flatten():
        value = (value << 1) | int(bit)
    hex_len = (size * size + 3) // 4
    return format(value, f"0{hex_len}x")


def _parse_hex(hash_str: str) -> int:
    """把十六进制指纹解析成整数（容忍 ``0x`` 前缀与前后空白，空串视为 0）。"""
    s = str(hash_str or "").strip().lower()
    if s.startswith("0x"):
        s = s[2:]
    if not s:
        return 0
    return int(s, 16)


def hamming(h1: str, h2: str) -> int:
    """两个十六进制哈希的汉明距离（不同二进制位的个数）。

    长度不一致时按数值比较（左侧补 0，例如 ``"f"`` 与 ``"0f"`` 距离为 0）。
    非法十六进制字符会抛 ``ValueError``。
    """
    a = _parse_hex(h1)
    b = _parse_hex(h2)
    return int((a ^ b).bit_count())


# --------------------------------------------------------------------------- #
# 分组辅助
# --------------------------------------------------------------------------- #
def _size_compatible(a: ImageRecord, b: ImageRecord) -> bool:
    """尺寸比是否允许合并：宽、高任一比值 < 0.5 视为不同取景，不合并。

    任一方尺寸未知（<=0）时不做尺寸限制（返回 True）。
    """
    if a.width <= 0 or a.height <= 0 or b.width <= 0 or b.height <= 0:
        return True
    w_ratio = min(a.width, b.width) / float(max(a.width, b.width))
    h_ratio = min(a.height, b.height) / float(max(a.height, b.height))
    return min(w_ratio, h_ratio) >= _MIN_SIZE_RATIO


def _num(v: Any) -> float:
    """安全地转 float，失败返回 0.0。"""
    try:
        if v is None:
            return 0.0
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def _fingerprint_stats(a: ImageRecord, b: ImageRecord) -> tuple[float, float] | None:
    """计算两条记录 16x16 灰度指纹的 ``(RMSE, 平均亮度差)``。

    任一记录缺 ``fingerprint``、长度不是 256、或含非数值时返回 ``None``
    （调用方据此退回纯 hash 判据）。
    """
    fa = a.fingerprint
    fb = b.fingerprint
    if not fa or not fb:
        return None
    if len(fa) != _FP_LEN or len(fb) != _FP_LEN:
        return None
    try:
        arr_a = np.asarray(fa, dtype=np.float64)
        arr_b = np.asarray(fb, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr_a.size != _FP_LEN or arr_b.size != _FP_LEN:
        return None
    diff = arr_a - arr_b
    rmse = float(np.sqrt(np.mean(diff * diff)))
    mean_diff = float(abs(arr_a.mean() - arr_b.mean()))
    return rmse, mean_diff


def _fingerprint_shape(a: ImageRecord, b: ImageRecord) -> tuple[float, float, float, float] | None:
    """计算两枚 16x16 指纹的**结构相似度**（消除整体亮度差异后比较）。

    返回 ``(norm_rmse, corr, std_a, std_b)``：

    - ``norm_rmse``：两枚指纹各自 z-score（减均值、除标准差）后的 RMSE；
    - ``corr``：归一化向量的内积，等价于皮尔逊相关系数（-1..1）；
    - ``std_a`` / ``std_b``：原始指纹的标准差，用于判断是否纯色/低细节。

    任一指纹缺失、长度非法、或标准差为 0（纯色图）时返回 ``None``——
    这类图没有可比较的结构，调用方应退回 RMSE 判据。
    """
    fa = a.fingerprint
    fb = b.fingerprint
    if not fa or not fb:
        return None
    if len(fa) != _FP_LEN or len(fb) != _FP_LEN:
        return None
    try:
        arr_a = np.asarray(fa, dtype=np.float64)
        arr_b = np.asarray(fb, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr_a.size != _FP_LEN or arr_b.size != _FP_LEN:
        return None
    std_a = float(arr_a.std())
    std_b = float(arr_b.std())
    if std_a < 1e-6 or std_b < 1e-6:
        return None
    za = (arr_a - arr_a.mean()) / std_a
    zb = (arr_b - arr_b.mean()) / std_b
    norm_rmse = float(np.sqrt(np.mean((za - zb) ** 2)))
    corr = float(np.mean(za * zb))
    return norm_rmse, corr, std_a, std_b


def _fingerprint_same_structure(a: ImageRecord, b: ImageRecord) -> bool:
    """两枚指纹在 z-score 归一化后是否**高度同构**（宽松 RMSE 下的强证据判据）。

    用于汉明距离略超阈值时的兜底：要求结构相似度比常规曝光变体更严
    （corr >= 0.95 且 norm_rmse <= 0.30），并排除纯色/低细节图。
    """
    shape = _fingerprint_shape(a, b)
    if shape is None:
        return False
    norm_rmse, corr, std_a, std_b = shape
    if std_a < _FP_FLAT_STD or std_b < _FP_FLAT_STD:
        return False
    return corr >= _FP_STRONG_CORR and norm_rmse <= _FP_STRONG_NORM_RMSE


def _structure_conflict(shape: tuple[float, float, float, float] | None, rmse: float) -> bool:
    """RMSE 很小、但两张图的「结构」完全对不上时，视为不同图。

    典型场景：两张不同的随机噪点图，平均后端都趋近同一个灰度，RMSE 只有 1 左右，
    但相关性接近 0 —— 不能因为 RMSE 小就合并。
    """
    if shape is None:
        return False
    _norm_rmse, corr, std_a, std_b = shape
    return (
        std_a >= _FP_FLAT_STD
        and std_b >= _FP_FLAT_STD
        and corr < _FP_CONFLICT_CORR
        and rmse > _FP_CONFLICT_RMSE
    )


def _fingerprint_duplicate(a: ImageRecord, b: ImageRecord, mode: str = "balanced") -> bool:
    """二次校验：16x16 灰度指纹是否“看起来是同一张图”。

    分两条路：

    1. **同曝光**（RMSE <= 28 且平均亮度差 <= 30）：本来就不重复；
       但如果两张都有明显结构、相关性却很低，说明是被平均后端均趋近灰的
       不同纹理（随机噪点、密集细节），不能因为 RMSE 小就合并。
    2. **曝光/对比度/白平衡变体**（RMSE 超限但不超过 120、结构 z-score 后
       高度一致）：同一张图调亮调暗、加对比度、偏色后结构不变，视为重复
       （``mode="conservative"`` 时不做这一步）。

    任一记录缺 ``fingerprint``、长度非法或为纯色（std=0）时退回纯 hash 判据。
    """
    stats = _fingerprint_stats(a, b)
    if stats is None:
        return True
    rmse, mean_diff = stats
    shape = _fingerprint_shape(a, b)

    if mode == "conservative":
        # 保守档：只认同曝光、几乎一模一样的；不做曝光变体合并
        if rmse > _CONSERVATIVE_RMSE_MAX or mean_diff > _CONSERVATIVE_MEAN_DIFF_MAX:
            return False
        return not _structure_conflict(shape, rmse)

    if rmse <= _FP_RMSE_MAX and mean_diff <= _FP_MEAN_DIFF_MAX:
        return not _structure_conflict(shape, rmse)

    # 曝光/对比度/白平衡变体路径
    hard_max = _AGGRESSIVE_RMSE_HARD_MAX if mode == "aggressive" else _FP_RMSE_HARD_MAX
    if rmse > hard_max:
        return False
    if shape is None:
        return False
    norm_rmse, corr, std_a, std_b = shape
    if std_a < _FP_FLAT_STD or std_b < _FP_FLAT_STD:
        return False
    return corr >= _FP_CORR_MIN and norm_rmse <= _FP_NORM_RMSE_MAX


def _pair_duplicate(a: ImageRecord, b: ImageRecord, dist: int, cfg: Config) -> bool:
    """判定两张已有 phash 的记录是否应合并（距离由调用方算好传入）。

    规则（见 CONTRACT 3.3 / Lead 追加要求）：
      - 尺寸比 < 0.5 不合并；
      - 汉明距离 <= ``cfg.hamming_threshold`` 视为相似；
      - 双方都有 time_ts 且时间差 <= ``cfg.dedupe_time_window``：阈值放宽
        ``_TIME_BONUS_BITS`` 位（时间加分）；
      - ``cfg.dedupe_require_time is True`` 时，双方都有时间但超出窗口 => 不合并
        （时间窗为硬条件）；任一方缺时间时无法判断，不作为硬条件；
      - hash 判定相似后，再用 16x16 灰度指纹做二次校验（RMSE / 平均亮度差）。
    """
    if not _size_compatible(a, b):
        return False

    both_time = a.time_ts is not None and b.time_ts is not None
    within_window = False
    if both_time:
        try:
            within_window = (
                abs(float(a.time_ts) - float(b.time_ts))  # type: ignore[arg-type]
                <= float(cfg.dedupe_time_window)
            )
        except (TypeError, ValueError):
            within_window = False

    if cfg.dedupe_require_time and both_time and not within_window:
        return False

    threshold = int(cfg.hamming_threshold) + (_TIME_BONUS_BITS if within_window else 0)
    mode = getattr(cfg, "dedupe_mode", "balanced")
    if mode == "conservative":
        threshold = min(threshold, _CONSERVATIVE_MAX_BITS)
    elif mode == "aggressive":
        threshold += _AGGRESSIVE_EXTRA_BITS

    if dist > threshold:
        # 结构兜底：大幅提亮/压暗会让 dHash 位翻转、距离超过阈值，
        # 但指纹 z-score 后高度同构时仍应视为同一张图的曝光变体。
        # 保守档不做这个兜底（用户明确要求「只并几乎一样的」）。
        if mode == "conservative":
            return False
        if dist <= threshold + _FP_STRUCT_EXTRA_BITS and _fingerprint_same_structure(a, b):
            return True
        return False

    # 二次校验：排除 dHash 碰撞（纯色/低细节图），缺指纹则放行
    return _fingerprint_duplicate(a, b, mode)


def _band_slices(nbits: int, count: int) -> list[tuple[int, int]]:
    """把 nbits 位尽量均分成 count 段，返回每段的 ``(shift, mask)``（高位在前）。"""
    count = max(1, min(int(count), int(nbits)))
    base, rem = divmod(nbits, count)
    bands: list[tuple[int, int]] = []
    shift = nbits
    for i in range(count):
        width = base + (1 if i < rem else 0)
        shift -= width
        bands.append((shift, (1 << width) - 1))
    return bands


def _iter_bucket_members(
    values: Sequence[int], nbits: int, max_distance: int
) -> Iterator[list[int]]:
    """按分段桶产出成员下标列表（只产出成员数 >= 2 的桶）。

    段数 = ``min(nbits, max_distance + 1)``；由鸽巢原理，汉明距离 <= max_distance
    的两条指纹至少有一段完全相同，因此一定同时出现在某个桶里。
    """
    n = len(values)
    if n < 2:
        return

    if max_distance >= nbits:
        # 极端配置（阈值 >= 位宽，等价于全部相似）：整体一个桶
        yield list(range(n))
        return

    bands = _band_slices(nbits, min(nbits, max(2, int(max_distance) + 1)))
    buckets: dict[tuple[int, int], list[int]] = {}
    for idx, value in enumerate(values):
        for band_idx, (shift, mask) in enumerate(bands):
            key = (band_idx, (value >> shift) & mask)
            bucket = buckets.get(key)
            if bucket is None:
                buckets[key] = [idx]
            else:
                bucket.append(idx)

    for members in buckets.values():
        if len(members) >= 2:
            yield members


def _bucket_close_pairs_py(
    members: Sequence[int], values: Sequence[int], max_distance: int
) -> Iterator[tuple[int, int, int]]:
    """纯 Python 兜底：逐对算汉明距离，只产出 <= max_distance 的对。"""
    m = len(members)
    for x in range(m - 1):
        i = members[x]
        vi = values[i]
        for y in range(x + 1, m):
            j = members[y]
            dist = int((vi ^ values[j]).bit_count())
            if dist <= max_distance:
                yield (i, j, dist) if i < j else (j, i, dist)


def _bucket_close_pairs_np(
    members: Sequence[int], values: Sequence[int], max_distance: int
) -> Iterator[tuple[int, int, int]]:
    """numpy 批量版：分块计算桶内两两 XOR 的 popcount，只产出命中对。

    分块（``_PAIR_CHUNK`` 行）是为了让最坏情况下（整个数据集落在同一个桶）
    内存占用仍然有界。
    """
    m = len(members)
    arr = np.fromiter((int(values[i]) for i in members), dtype=np.uint64, count=m)
    cols = np.arange(m, dtype=np.int64)
    for start in range(0, m, _PAIR_CHUNK):
        end = min(m, start + _PAIR_CHUNK)
        chunk = arr[start:end]
        dist = np.bitwise_count(chunk[:, None] ^ arr[None, :])  # (chunk, m) uint8
        rows = np.arange(start, end, dtype=np.int64)[:, None]
        mask = (cols[None, :] > rows) & (dist <= max_distance)
        hit_rows, hit_cols = np.nonzero(mask)
        for rr, cc in zip(hit_rows.tolist(), hit_cols.tolist()):
            i = members[start + rr]
            j = members[cc]
            d = int(dist[rr, cc])
            yield (i, j, d) if i < j else (j, i, d)


def _iter_close_pairs(
    values: Sequence[int], nbits: int, max_distance: int
) -> Iterator[tuple[int, int, int]]:
    """分段桶 + 桶内精确校验，逐个产出 ``(i, j, hamming距离)``（距离 <= max_distance）。

    这是 ``group_records`` 的实际候选生成器：桶内用 numpy 批量算汉明距离
    （不可用时退回纯 Python），避免了 n*(n-1)/2 的所有两两比较。
    """
    for members in _iter_bucket_members(values, nbits, max_distance):
        if len(members) < _NP_MIN_BUCKET or not _HAS_NP_BITCOUNT:
            yield from _bucket_close_pairs_py(members, values, max_distance)
        else:
            yield from _bucket_close_pairs_np(members, values, max_distance)


def _iter_candidate_pairs(
    values: Sequence[int], nbits: int, max_distance: int
) -> Iterator[tuple[int, int]]:
    """产出分段桶里的全部候选下标对（不校验距离，供测试统计候选规模）。"""
    for members in _iter_bucket_members(values, nbits, max_distance):
        m = len(members)
        for x in range(m - 1):
            i = members[x]
            for y in range(x + 1, m):
                j = members[y]
                yield (i, j) if i < j else (j, i)


def _candidate_pairs(values: Sequence[int], nbits: int, max_distance: int) -> set[tuple[int, int]]:
    """分段桶候选对的集合形式（供测试/调试统计数量，内存 O(候选对数)）。"""
    return set(_iter_candidate_pairs(values, nbits, max_distance))


class _DSU:
    """并查集（路径压缩 + 按秩合并）。"""

    __slots__ = ("parent", "rank")

    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        parent = self.parent
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:  # 路径压缩
            parent[x], x = root, parent[x]
        return root

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        rank = self.rank
        if rank[ra] < rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if rank[ra] == rank[rb]:
            rank[ra] += 1
        return True


# --------------------------------------------------------------------------- #
# 分组与择优
# --------------------------------------------------------------------------- #
def group_records(records: list[ImageRecord], cfg: Config) -> list[list[ImageRecord]]:
    """把相似图分组成簇。

    规则：
      - ``hamming(phash) <= cfg.hamming_threshold`` 视为相似；
      - hash 相似后，若双方都有 16x16 灰度指纹（``fingerprint``，长度 256），
        再做二次校验：RMSE > 28 或平均亮度差 > 30 => 不合并（排除纯色/低细节图
        的 dHash 碰撞）；任一缺失时退回纯 hash 判据；
      - 尺寸比 < 0.5 不合并（不同取景/裁剪）；
      - 双方都有拍摄时间且时间差 <= ``cfg.dedupe_time_window`` 时哈希阈值放宽
        ``_TIME_BONUS_BITS`` 位；``cfg.dedupe_require_time=True`` 时时间窗是硬条件；
      - 长度 >= 2 的是重复组，长度为 1 的组也会返回（调用方需要保留）；
      - ``record.phash is None`` 或已标 ``error`` 的记录跳过，不出现在任何组里。

    返回：
        组列表；组内顺序与 ``records`` 输入顺序一致，组间顺序按各组首个成员出现顺序。
    """
    usable: list[ImageRecord] = []
    values: list[int] = []
    hex_lengths: list[int] = []

    for rec in records:
        if rec.error is not None:
            continue
        if not rec.phash:
            continue
        raw = str(rec.phash).strip().lower()
        if raw.startswith("0x"):
            raw = raw[2:]
        if not raw:
            continue
        try:
            value = int(raw, 16)
        except ValueError:
            continue  # 非法指纹：跳过该条，不影响整批
        usable.append(rec)
        values.append(value)
        hex_lengths.append(len(raw))

    if not usable:
        return []

    nbits = max(4, max(hex_lengths) * 4)
    # 分桶的候选距离要比判定阈值宽：曝光变体的 dHash 可能翻转若干位（实测亮度 ×1.35
    # 到 11 位），这些对必须先进候选集，才能交给指纹结构兜底重新判定。
    max_distance = (
        max(0, int(cfg.hamming_threshold)) + _TIME_BONUS_BITS + _FP_STRUCT_EXTRA_BITS
    )

    # 星型聚类，而不是并查集的传递闭包：每个簇只有一个中心，新成员必须与中心
    # **直接**相似才能并进来。纯传递闭包会把 A~B、B~C 串成 A/B/C 一组——实测 800
    # 张互不相同的图被串成两个 300+ 张的巨型组，真实场景里几百张连拍同样会中招
    # （A 和 Z 完全不像，却因为中间隔着 B、C… 被并成一张），那是灾难性的漏图。
    leader: dict[int, int] = {}
    members: dict[int, list[int]] = {}

    def _hdist(x: int, y: int) -> int:
        return int(values[x] ^ values[y]).bit_count()

    seen: set[int] = set()

    def _seen_ref(i: int, j: int) -> bool:
        """候选对去重：同一对会在多个分段桶里重复产出，只处理一次。"""
        key = (i << 32) | j
        if key in seen:
            return True
        seen.add(key)
        return False

    for i, j, dist in _iter_close_pairs(values, nbits, max_distance):
        if _seen_ref(i, j):
            continue
        li = leader.get(i, i)
        lj = leader.get(j, j)
        if li == lj:  # 已同簇：跳过（候选对会跨桶重复产出，先判它省掉重复计算）
            continue
        if not _pair_duplicate(usable[i], usable[j], dist, cfg):
            continue
        li = leader.get(i, i)
        lj = leader.get(j, j)
        if li == lj:
            continue
        if li == i and lj == j:
            leader[j] = i
            bucket = members.get(i)
            if bucket is None:
                members[i] = [i, j]
            else:
                bucket.append(j)
            continue
        if li == i:  # i 还没成簇，j 已有中心：i 必须与 j 的中心直接相似
            if _pair_duplicate(usable[i], usable[lj], _hdist(i, lj), cfg):
                leader[i] = lj
                members[lj].append(i)
            continue
        if lj == j:  # j 还没成簇，i 已有中心：j 必须与 i 的中心直接相似
            if _pair_duplicate(usable[j], usable[li], _hdist(j, li), cfg):
                leader[j] = li
                members[li].append(j)
            continue
        # 两个簇相遇：只有两个中心直接相似才合并（否则保持各自独立）
        if not _pair_duplicate(usable[li], usable[lj], _hdist(li, lj), cfg):
            continue
        keep, drop = (li, lj) if li < lj else (lj, li)
        for m in members[drop]:
            leader[m] = keep
        members[keep].extend(members[drop])
        members[keep].sort()
        del members[drop]

    groups: dict[int, list[ImageRecord]] = {}
    order: list[int] = []
    for i, rec in enumerate(usable):
        root = leader.get(i, i)
        bucket = groups.get(root)
        if bucket is None:
            groups[root] = [rec]
            order.append(root)
        else:
            bucket.append(rec)
    return [groups[root] for root in order]


def _pick_winner_key(rec: ImageRecord, score_attr: str) -> tuple[float, float, int]:
    """择优排序键：``(score_attr, tech_score, size)`` 依次比较。"""
    score = _num(getattr(rec, score_attr, 0.0))
    tech = _num((rec.scores or {}).get("tech"))
    if tech == 0.0 and rec.tech:
        tech = _num(rec.tech.get("tech_score"))
    return (score, tech, int(rec.size or 0))


def _cast_outlier_penalties(members: list[ImageRecord]) -> dict[int, float]:
    """组内色偏离群者的最终分惩罚（下标 -> 扣分）。

    物理依据：连拍几秒内自动白平衡基本不变，同组多数帧的 ``R/G``、``B/G``
    应当一致；明显偏离中位数的那张通常是白平衡失误。组内不足 3 张、或记录
    缺 ``color_ratio`` 时不做判断（宁可漏判，不可误伤）。
    """
    rows: list[tuple[int, float, float]] = []
    for i, rec in enumerate(members):
        cr = getattr(rec, "color_ratio", None)
        if not cr:
            continue
        rg, bg = float(cr[0]), float(cr[1])
        if rg <= 0.0 or bg <= 0.0:
            continue
        rows.append((i, rg, bg))
    if len(rows) < 3:
        return {}
    rg_sorted = sorted(r[1] for r in rows)
    bg_sorted = sorted(r[2] for r in rows)
    mid = len(rows) // 2
    rg_med = rg_sorted[mid]
    bg_med = bg_sorted[mid]
    out: dict[int, float] = {}
    for i, rg, bg in rows:
        dev = max(abs(rg - rg_med), abs(bg - bg_med))
        if dev > _CAST_OUTLIER_DEV:
            out[i] = min(_CAST_OUTLIER_MAX, (dev - _CAST_OUTLIER_DEV) * _CAST_OUTLIER_GAIN)
    return out


def resolve_duplicates(
    records: list[ImageRecord], groups: list[list[ImageRecord]], score_attr: str = "final_score"
) -> int:
    """组内择优：保留 ``score_attr`` 最高的一张，其余标记为重复。

    择优顺序：``score_attr`` 高者胜 → 平局比 ``scores['tech']``（清晰度）→ 再平局
    比文件字节数（``size``）大者胜。组内白平衡明显跑偏的成员按
    :func:`_cast_outlier_penalties` 扣分后再比，避免连拍里选出一张偏色图。

    对每个长度 >= 2 的组（组 id 依次为 ``g1``、``g2``...）：
      - 胜者：保留原 verdict，写入 ``group_id``；
      - 其余：``verdict='duplicate'``、``duplicate_of=胜者 path``、``group_id='gN'``，
        并追加一条中文原因；
      - 已标 ``error`` 的图不参与（既不参赛也不会被标记）。

    返回：
        被标记为 ``duplicate`` 的张数。
    """
    marked = 0
    group_no = 0

    for group in groups:
        members = [rec for rec in group if rec.error is None]
        if len(members) < 2:
            continue
        group_no += 1
        group_id = f"g{group_no}"
        penalties = _cast_outlier_penalties(members)

        def _adj_key(idx: int, rec: ImageRecord) -> tuple[float, float, int]:
            key = list(_pick_winner_key(rec, score_attr))
            key[0] -= penalties.get(idx, 0.0)
            return (key[0], key[1], key[2])

        winner_idx, winner = max(list(enumerate(members)), key=lambda p: _adj_key(*p))

        for idx, rec in enumerate(members):
            rec.group_id = group_id
            if idx == winner_idx:
                rec.duplicate_of = None
                continue
            rec.verdict = "duplicate"
            rec.duplicate_of = winner.path
            reason = f"重复：保留 {winner.rel or winner.name or winner.path}"
            if idx in penalties and penalties[idx] > 0:
                reason += "（本张白平衡偏离同组多数帧，已降权）"
            if reason not in rec.reasons:
                rec.reasons.append(reason)
            marked += 1

    return marked
