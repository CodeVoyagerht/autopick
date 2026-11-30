# -*- coding: utf-8 -*-
"""审美构图评分（接口见 docs/CONTRACT.md 3.2，worker A 实现）。

纯启发式、离线，只依赖标准库 + numpy + Pillow。评分维度：

- ``composition``：显著性质心到最近三分点 / 画面中心的距离打分（无明确主体时取中性分）；
  地平线歪斜额外扣分——Hough 找贯穿画面的长分界线，倾角 2-25 度且两侧是不同区域才判定；
- ``saliency``：显著图峰值相对背景的突出程度 × 绝对强度（画面是否存在明确主体）；
- ``subject_ratio``：主体像素占比（显著度 >= 峰值一半）是否落在适宜区间；
- ``color``：Hasler-Süsstrunk 色彩丰富度 + 平均饱和度；
- ``contrast``：灰度标准差；
- ``aesthetic_score``：以上加权总分。

显著图 = 灰度梯度幅值 + 颜色偏离**局部**均值（缩小再放大近似局部平均）的距离，
归一化后高斯平滑；统计量在去掉 7% 边框的内区计算（避免图像边界伪影被当成主体），
再减去背景均值、按峰值归一化并做平方锐化，最后降采样到 ``cfg.saliency_grid``
网格算质心 / 熵 / 主体占比——工作图长边只有 256，速度与稳定性兼顾。
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

from . import util
from .config import Config
from .models import ImageRecord

# ---- 工作分辨率 ----
_WORK_LONG_SIDE = 256        # 显著图工作分辨率（长边），只缩不放
_DEFAULT_GRID = 16           # cfg.saliency_grid 缺失时的兜底网格

# ---- 显著图 ----
_SAL_GRAD_W = 0.50           # 梯度分量权重
_SAL_COLOR_W = 0.50          # 颜色偏离分量权重
_SAL_GRAD_REF = 30.0         # 梯度归一化参考值（灰度级/像素）
_SAL_COLOR_REF = 0.04        # 颜色偏离归一化参考值（归一化到 0-1 的距离）
_SAL_SCALE = 85.0            # 转 uint8 做高斯模糊的放大倍数
_SAL_MARGIN = 0.07           # 统计时剔除的边框比例（抑制图像边界伪影）
_SAL_EMPTY = 0.012           # 内区峰值低于此值视为「无主体」
_SAL_ABS_REF = 0.30          # 绝对强度参考：峰值达到该值才算强主体
_SAL_GAIN = 1.35             # 突出程度 -> 显著性分数的放大倍数
_SAL_SHARPEN = 2.0           # 显著图归一化后的锐化指数（压背景、凸主体）
_LOCAL_WINDOW = 8            # 局部平均窗口（缩小倍数）
_BLUR_DIV = 20.0             # 高斯模糊半径 = 长边 / 该值

# ---- 构图 ----
_THIRDS = ((1.0 / 3.0, 1.0 / 3.0), (2.0 / 3.0, 1.0 / 3.0),
           (1.0 / 3.0, 2.0 / 3.0), (2.0 / 3.0, 2.0 / 3.0))
_THIRDS_SPAN = 0.40          # 到三分点距离 0.40 时构图分归 0
_CENTER_SPAN = 0.42          # 到中心距离 0.42 时构图分归 0
_COMPOSITION_NEUTRAL = 45.0  # 无明确主体时的中性构图分
_COMPOSITION_GATE = 0.35     # 显著性达到 35 分时构图完全生效
# 构图位置容差：离理想位置（三分点/画面中心）3% 画幅以内不扣分。摄影构图本来
# 就不可能精确到小数点——实测质心偏离三分点 3% 就掉到 92 分、偏离 8% 只剩 79，
# 对「大概在三分线上」的正常构图太苛刻。
_COMPOSITION_FREE_RADIUS = 0.03

# 主体占比适宜度锚点：(占比, 分数)，单调分段线性。
# 小主体段不能太苛刻——环境人像、风光里的点景（小船、飞鸟、月亮）都是成熟构图，
# 主体只占画面 0.5%-1.5% 就给 45-80 分是过罚；但也不能一律满分（主体小到看不清
# 就是构图失败），所以保留 0→0 的起点和 0.002 的 50 分。
_SUBJECT_PCT_POINTS: list[tuple[float, float]] = [
    (0.000, 0.0),
    (0.002, 50.0),
    (0.006, 78.0),
    (0.015, 90.0),
    (0.040, 100.0),
    (0.300, 100.0),
    (0.550, 55.0),
    (0.800, 15.0),
    (1.000, 0.0),
]

# 显著度很高说明画面确有明确主体，但「显著度 >= 峰值一半」的网格占比在大主体
# （微距、特写、主体占画面 30%-90%）时会因为「减均值 + 平方锐化」被压平而失真
# （实测占比在 0 到 0.19 之间随机抖动）。这时不能按「没有主体」扣到 0 分，
# 否则同一张微距图可能 0 分也可能 96 分。给一个中性保底。
_SUBJECT_STRONG_SALIENCY = 60.0
_SUBJECT_SALIENT_MIN_SCORE = 60.0
_SUBJECT_MIN_SALIENCY = 20.0  # 显著性低于该值时认为没有主体，占比分记 0

# 色彩分归一化参考：色彩丰富度 ~70、饱和度 ~0.45 视为满分
_COLORFULNESS_REF = 70.0
_SAT_REF = 0.45
_COLOR_CF_W = 0.65           # 色彩分里色彩丰富度权重
_COLOR_SAT_W = 0.35          # 色彩分里饱和度权重
_CONTRAST_GAIN = 1.8         # 灰度标准差 -> 对比度分（std≈56 满分；真实照片 std 多在 30-55）

# ---- 黑白照片与低饱和风格 ----
# 黑白照片（饱和度≈0、无色度）如果按「色彩丰富度」评就是 0 分——但黑白是成熟的
# 摄影风格，一张层次丰富的黑白照被判 0 分是明显的风格偏见。所以黑白改用「灰度
# 层次」评：直方图熵低 = 死白/死黑/少层次，熵高 = 全色调覆盖。
_BW_SAT_MAX = 0.03           # 平均饱和度低于此值 + 色彩丰富度极低 -> 视为黑白
_BW_CF_MAX = 10.0
_BW_TONE_LO = 3.0            # 灰度熵 3.0 以下 -> 0 分（死黑/死白/大片色块）
_BW_TONE_HI = 6.0            # 灰度熵 6.0 以上 -> 100 分（层次丰富）
# 只看熵会误伤「大面积均匀背景 + 有对比的主体」：阴天灰调人像、雪地小树、棚拍
# 白底产品、逆光剪影都是一个色调占满画面、直方图熵很低，但明暗跨度大、主体清晰。
# 所以同时看 1%-99% 分位跨度：低于 25 几乎没有明暗对比，150 以上算全范围。
_BW_SPAN_LO = 25.0
_BW_SPAN_HI = 150.0
# 彩色低饱和（日系、莫兰迪、雾天）不该线性掉到 0：饱和度分保留 55% 的底线。
_COLOR_SAT_FLOOR = 0.55
# 过饱和（HDR 假色、拉过头）轻扣：饱和度超过 0.70 后每 0.1 扣 6 分。
_COLOR_SAT_HIGH = 0.70
_COLOR_SAT_OVER_PENALTY = 60.0

# ---- 地平线倾斜（摄影构图硬伤）----
# 显著图质心法看不见地平线歪了：地平线横穿画面，质心本来就在中心附近，
# 歪斜反而可能让质心更靠中心（实测倾斜 30° 的构图分比水平高约 10 分）。
# 所以单独用 Hough 找「贯穿画面的长分界线」并检查倾角。
_TILT_BAND = 10.0            # 分界线两侧取样带宽（工作图像素）
_TILT_MIN_DIFF = 15.0        # 两侧平均灰度差低于此值 -> 是线状物（电线/树枝），不是区域分界线
_TILT_MIN_PHI = 2.0          # 倾斜小于该角度视为水平（正常手持容差）
_TILT_FULL_PHI = 15.0        # 倾斜达到该角度时构图分打满折
_TILT_MIN_FACTOR = 0.55      # 倾斜满折时的构图分系数
_TILT_PEAK_RATIO = 0.60      # Hough 峰值至少占工作图长边的比例（线要贯穿画面）

# 水平分界线的构图分锚点：(线高 0-1, 分数)。三分位附近最好，正中（二分构图）次之，贴边最差。
_HORIZON_LINE_POINTS: list[tuple[float, float]] = [
    (0.00, 50.0), (0.12, 60.0), (0.28, 90.0), (0.38, 92.0),
    (0.50, 80.0), (0.62, 92.0), (0.72, 90.0), (0.88, 60.0), (1.00, 50.0),
]

# 审美总分权重（合计 1.0）
_AESTHETIC_WEIGHTS: dict[str, float] = {
    "composition": 0.34,
    "saliency": 0.18,
    "subject_ratio": 0.13,
    "color": 0.20,
    "contrast": 0.15,
}

# 关于「画面杂乱度」为什么没有做成评分维度（实测记录，别再试一遍）：
#   试过两个指标都不成立——
#   1) 显著图能量集中度（top 25% 网格占总能量比例）：合成图干净 1.00 / 杂乱 0.84-0.95，
#      真实照片 0.72-0.96，区分度不足；
#   2) 背景显著能量占比：真实照片 0.385-0.881（货架陈列 0.881、雕像风景 0.582），
#      跨度大到无法定阈值。
#   更根本的问题：杂乱彩色背景会抬高对比度（12 → 35-47），contrast 加分会盖过
#   saliency 掉分的部分，导致「越乱分越高」。要做准必须理解画面内容（语义），
#   纯几何统计做不到。集中度仍留在 detail.saliency_concentration 里供排查用。


def _piecewise(x: float, points: list[tuple[float, float]]) -> float:
    """在升序锚点上做分段线性插值，两端取端点值。"""
    if not points:
        return 0.0
    if x <= points[0][0]:
        return float(points[0][1])
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x <= x1:
            if x1 <= x0:
                return float(y1)
            t = (x - x0) / (x1 - x0)
            return float(y0 + (y1 - y0) * t)
    return float(points[-1][1])


def _work_arrays(img: "Any") -> tuple[np.ndarray, np.ndarray]:
    """把图缩到长边 _WORK_LONG_SIDE，返回 (RGB float32, 灰度 float32)。"""
    w, h = img.size
    long_side = max(w, h)
    work = img
    if long_side > _WORK_LONG_SIDE:
        scale = _WORK_LONG_SIDE / float(long_side)
        work = img.resize(
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            Image.BOX,
        )
    arr = util.image_to_array(work)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    arr = arr.astype(np.float32, copy=False)
    return arr, util.to_gray(arr)


def _local_mean(arr: np.ndarray, window: int = _LOCAL_WINDOW) -> np.ndarray:
    """估计局部平均颜色：缩小再双线性放大（近似 box 模糊，O(1) 依赖 PIL）。"""
    h, w = arr.shape[:2]
    if h < 2 or w < 2:
        return arr.copy()
    sw = max(1, w // window)
    sh = max(1, h // window)
    if sw >= w or sh >= h:
        return arr.copy()
    im = Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8))
    small = im.resize((sw, sh), Image.BILINEAR)
    return np.asarray(small.resize((w, h), Image.BILINEAR), dtype=np.float32)


def _saliency_map(arr: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """计算平滑后的显著图（未归一化，float32，与工作图同尺寸）。

    两个分量：
      1) 灰度梯度幅值（前后向差分绝对值相加）——抓边缘/纹理；
      2) 像素颜色与**局部**平均颜色的距离——抓与周围环境不同的主体
         （用局部而非全局均值，避免大范围渐变背景被整体当成主体）。
    加权融合后用 PIL 高斯模糊（半径 ≈ 长边/20）平滑，让质心稳定。
    """
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:] = np.abs(np.diff(gray, axis=1))
    gy[1:, :] = np.abs(np.diff(gray, axis=0))
    grad = np.clip((gx + gy) / _SAL_GRAD_REF, 0.0, 2.0)

    diff = arr - _local_mean(arr)
    dev = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff)) / (math.sqrt(3.0) * 255.0)
    ldev = np.clip(dev / _SAL_COLOR_REF, 0.0, 2.0)

    raw = _SAL_GRAD_W * grad + _SAL_COLOR_W * ldev

    long_side = max(gray.shape)
    radius = max(1.0, long_side / _BLUR_DIV)
    im = Image.fromarray(np.clip(raw * _SAL_SCALE, 0.0, 255.0).astype(np.uint8))
    im = im.filter(ImageFilter.GaussianBlur(radius=radius))
    return np.asarray(im, dtype=np.float32) / _SAL_SCALE


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    """把二值 mask 里被围住的孔洞填上（返回填充后的主体区域）。

    做法：逐行取每行首个/末个命中格之间的全部格子，再逐列做一遍。主体大致是凸的
    时候这等价于孔洞填充，且是 O(h·w) 的 numpy 扫描（256 长边约 1ms），比逐格
    BFS 快一个数量级。

    为什么需要：显著图只对**边缘**敏感——均匀大主体内部没有梯度，减背景均值后
    接近 0，只有轮廓一圈是亮的。直接数「显著值过半的格子」只会数到轮廓，把
    占画面 70% 的主体算成 5-10%，subject_ratio 因此被系统性高估。
    """
    filled = mask.copy()
    for y in range(mask.shape[0]):
        idx = np.flatnonzero(mask[y])
        if idx.size >= 2:
            filled[y, idx[0]:idx[-1] + 1] = True
    for x in range(filled.shape[1]):
        idx = np.flatnonzero(filled[:, x])
        if idx.size >= 2:
            filled[idx[0]:idx[-1] + 1, x] = True
    return filled


def _saliency_metrics(sm: np.ndarray, grid: int) -> dict[str, float]:
    """从平滑显著图提取质心 / 熵 / 主体占比 / 突出程度 / 显著性分数。"""
    h, w = sm.shape
    b = int(round(_SAL_MARGIN * min(h, w)))
    b = max(0, min(b, (min(h, w) - 3) // 2))

    empty: dict[str, float] = {
        "cx": 0.5, "cy": 0.5, "entropy": 0.0, "concentration": 0.0,
        "subject_pct": 0.0, "prominence": 0.0, "saliency": 0.0,
    }
    if h < 3 or w < 3:
        return empty

    inner = sm[b:h - b, b:w - b]
    if inner.size < 1:
        inner = sm
    peak = float(inner.max())
    mean = float(inner.mean())
    if peak <= _SAL_EMPTY:
        return empty

    # 突出程度（相对背景的峰值）与绝对强度（绝对峰值）共同决定显著性强弱
    prominence = max(0.0, (peak - mean) / (peak + 1e-6))
    absolute = min(1.0, peak / _SAL_ABS_REF)
    saliency = util.clamp(100.0 * min(1.0, prominence * _SAL_GAIN) * absolute)
    if saliency <= 0.0:
        empty.update(prominence=prominence, saliency=saliency)
        return empty

    # 减背景均值 + 边框清零 + 平方锐化：只保留明显高于背景的区域
    focus = np.clip(sm - mean, 0.0, None)
    if b > 0:
        focus[:b, :] = 0.0
        focus[-b:, :] = 0.0
        focus[:, :b] = 0.0
        focus[:, -b:] = 0.0
    fp = float(focus.max())
    if fp <= 1e-9:
        empty.update(prominence=prominence, saliency=saliency)
        return empty
    norm = np.clip(focus / fp, 0.0, 1.0) ** _SAL_SHARPEN

    # 主体占比：在原始分辨率上二值化再填补内部。16×16 网格太粗，均匀大主体在网格上
    # 只剩薄薄一圈边，直接数格子会把占画面 70% 的主体算成 5-10%（见 _fill_holes）。
    mask = norm >= 0.5
    subject_pct = float(_fill_holes(mask).mean()) if mask.any() else 0.0

    im = Image.fromarray((norm * 255.0).astype(np.uint8))
    im = im.resize((grid, grid), Image.BILINEAR)
    g = np.asarray(im, dtype=np.float32) / 255.0
    total = float(g.sum())
    if total <= 1e-6:
        empty.update(prominence=prominence, saliency=saliency)
        return empty

    centers = (np.arange(grid, dtype=np.float32) + 0.5) / float(grid)
    col_w = g.sum(axis=0)
    row_w = g.sum(axis=1)
    cx = float((col_w * centers).sum() / total)
    cy = float((row_w * centers).sum() / total)

    p = g / total
    nz = p > 0.0
    entropy = 0.0
    if nz.any() and grid > 1:
        entropy = float(-(p[nz] * np.log(p[nz])).sum() / math.log(float(grid * grid)))
    entropy = min(1.0, max(0.0, entropy))

    # 能量集中度（top 25% 格子占总能量）：只作为 detail 里的排查参考，
    # 不进评分——实测它区分不了「背景杂乱」和「画面内容本身复杂」。
    flat = np.sort(g.ravel())[::-1]
    top_n = max(1, int(flat.size * 0.25))
    concentration = float(flat[:top_n].sum() / (total + 1e-9))

    return {
        "cx": min(1.0, max(0.0, cx)),
        "cy": min(1.0, max(0.0, cy)),
        "entropy": entropy,
        "concentration": min(1.0, max(0.0, concentration)),
        "subject_pct": subject_pct,
        "prominence": prominence,
        "saliency": saliency,
    }


def _composition_score(cx: float, cy: float, saliency: float) -> tuple[float, float]:
    """构图分与到最近三分点的距离。

    取「到最近三分点的分」与「到画面中心的分」的较大值；显著性不足时向中性分
    45 收缩——一张没有主体的均匀图不应被当成「完美构图」。
    """
    d_thirds = min(math.hypot(cx - px, cy - py) for px, py in _THIRDS)
    d_center = math.hypot(cx - 0.5, cy - 0.5)
    s_thirds = 100.0 * max(
        0.0, 1.0 - max(0.0, d_thirds - _COMPOSITION_FREE_RADIUS) / _THIRDS_SPAN
    )
    s_center = 100.0 * max(
        0.0, 1.0 - max(0.0, d_center - _COMPOSITION_FREE_RADIUS) / _CENTER_SPAN
    )
    raw = max(s_thirds, s_center)
    gate = min(1.0, (saliency / 100.0) / _COMPOSITION_GATE)
    return _COMPOSITION_NEUTRAL + (raw - _COMPOSITION_NEUTRAL) * gate, d_thirds


def _color_metrics(arr: np.ndarray) -> tuple[float, float]:
    """返回 (Hasler-Süsstrunk 色彩丰富度, 平均饱和度)。"""
    r = arr[..., 0]
    g = arr[..., 1]
    b = arr[..., 2]
    rg = r - g
    yb = 0.5 * (r + g) - b
    std_rg = float(rg.std())
    std_yb = float(yb.std())
    mean_rg = abs(float(rg.mean()))
    mean_yb = abs(float(yb.mean()))
    colorfulness = math.sqrt(std_rg * std_rg + std_yb * std_yb) + 0.3 * math.sqrt(
        mean_rg * mean_rg + mean_yb * mean_yb
    )

    mx = arr.max(axis=2)
    mn = arr.min(axis=2)
    sat = np.where(mx > 1e-3, (mx - mn) / np.maximum(mx, 1e-3), 0.0)
    return colorfulness, float(sat.mean())


def _gray_entropy(gray: np.ndarray) -> float:
    """灰度直方图熵（0-8 bits）。衡量黑白照片的「层次是否丰富」。

    全色调覆盖的照片熵接近 7，死白/死黑/大片纯色块的照片熵很低。
    """
    hist = np.bincount(gray.astype(np.uint8).ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    if total <= 0:
        return 0.0
    p = hist / total
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def _tone_span(gray: np.ndarray) -> float:
    """灰度 1%-99% 分位跨度（0-255）。衡量画面「有没有明暗跨度」。"""
    lo, hi = np.percentile(gray, [1.0, 99.0])
    return float(hi - lo)


def _tone_score(gray: np.ndarray) -> float:
    """黑白/低饱和画面的色调分：熵（层次丰富度）+ 跨度（明暗范围）各占一半。

    熵为主、跨度为辅：只看熵会把「大面积均匀背景 + 有对比的主体」判成 0（阴天
    灰调人像、雪地小树、棚拍白底产品、逆光剪影都是一个色调占满画面、直方图熵
    很低，但主体清晰）；只看跨度又会被「死白带噪点」骗分。所以两者各半。
    """
    ent = _gray_entropy(gray)
    ent_score = util.clamp((ent - _BW_TONE_LO) / (_BW_TONE_HI - _BW_TONE_LO) * 100.0)
    span_score = util.clamp(
        (_tone_span(gray) - _BW_SPAN_LO) / (_BW_SPAN_HI - _BW_SPAN_LO) * 100.0
    )
    return util.clamp(0.5 * ent_score + 0.5 * span_score)


def _color_score(arr: np.ndarray, gray: np.ndarray) -> tuple[float, float, float, bool]:
    """色彩分。返回 ``(color, colorfulness, sat_mean, is_mono)``。

    三个分支，分别对应三类真实的摄影风格：

    - **黑白照片**（饱和度 ≈ 0 且几乎无色度）：不按「色彩丰富」评 0 分——黑白是
      成熟的风格选择。改按灰色调评：熵（层次是否丰富）+ 明暗跨度（有没有对比）各半。
    - **彩色低饱和**（日系、莫兰迪、雾天）：饱和度分保留 55% 的底线，不线性掉到 0。
    - **彩色过饱和**（HDR 假色、饱和度拉过头）：超过 0.70 后轻扣，避免「越艳越好」。
    """
    colorfulness, sat_mean = _color_metrics(arr)

    if sat_mean < _BW_SAT_MAX and colorfulness < _BW_CF_MAX:
        return _tone_score(gray), colorfulness, sat_mean, True

    cf_score = util.clamp(colorfulness / _COLORFULNESS_REF * 100.0)
    sat_raw = util.clamp(sat_mean / _SAT_REF * 100.0)
    sat_score = _COLOR_SAT_FLOOR * 100.0 + (1.0 - _COLOR_SAT_FLOOR) * sat_raw
    if sat_mean > _COLOR_SAT_HIGH:
        sat_score -= (sat_mean - _COLOR_SAT_HIGH) * _COLOR_SAT_OVER_PENALTY
    color = util.clamp(_COLOR_CF_W * cf_score + _COLOR_SAT_W * util.clamp(sat_score))
    return color, colorfulness, sat_mean, False


def _horizon_line(gray: np.ndarray) -> tuple[float, float] | None:
    """检测画面里「接近水平的长分界线」（地平线 / 海平面 / 桌面边缘）。

    做法：简化边缘（梯度幅值取前 10%）→ Hough 变换找最长直线 → 比较直线两侧的
    平均灰度。只有同时满足三个条件才认为找到了分界线：

    1) 线足够长——Hough 峰值覆盖长度 ≥ 工作图长边的 60%（贯穿画面，而不是一小段）；
    2) 是「区域分界线」而不是「线状物」——两侧平均灰度差 ≥ 15（天空/地面差别大；
       电线、树枝这类两侧是同一背景）；
    3) 方向接近水平——倾角在 ±45 度以内（垂直的汇聚线不是地平线）。

    返回 ``(倾角_度, 线高)``：倾角有符号（正 = 顺时针歪），``线高`` 是该直线在画面
    水平中心处的 y 坐标归一化到 0-1（1 = 底边）。没有明显长分界线时返回 None。
    """
    h, w = gray.shape
    if h < 8 or w < 8:
        return None
    long_side = float(max(h, w))

    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:] = np.abs(np.diff(gray, axis=1))
    gy[1:, :] = np.abs(np.diff(gray, axis=0))
    mag = np.hypot(gx, gy)
    thr = max(float(np.percentile(mag, 90)), 10.0)
    ys, xs = np.nonzero(mag > thr)
    if xs.size < 30:
        return None
    xs = xs.astype(np.float32)
    ys = ys.astype(np.float32)

    best_peak = 0
    best_theta = 90.0
    best_rho = 0.0
    for theta in np.arange(0.0, 180.0, 1.0):
        rad = math.radians(theta)
        rho = xs * math.cos(rad) + ys * math.sin(rad)
        rho_min = float(rho.min())
        bins = np.round((rho - rho_min) * 0.5).astype(np.int32)
        hist = np.bincount(bins)
        k = int(hist.argmax())
        peak = int(hist[k])
        if peak > best_peak:
            best_peak = peak
            best_theta = float(theta)
            best_rho = rho_min + k * 2.0

    if best_peak < _TILT_PEAK_RATIO * long_side:
        return None
    if not (45.0 <= best_theta <= 135.0):
        return None

    rad = math.radians(best_theta)
    c, s = math.cos(rad), math.sin(rad)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist = xx * c + yy * s - best_rho
    left = (dist > -_TILT_BAND) & (dist < -2.0)
    right = (dist > 2.0) & (dist < _TILT_BAND)
    if int(left.sum()) < 40 or int(right.sum()) < 40:
        return None
    diff = abs(float(gray[left].mean() - gray[right].mean()))
    if diff < _TILT_MIN_DIFF:
        return None

    y_at_center = (best_rho - (w / 2.0) * c) / s
    line_cy = min(1.0, max(0.0, y_at_center / h))
    return best_theta - 90.0, line_cy


def _horizon_composition(line_cy: float) -> float:
    """水平分界线的构图分：地平线放在三分位附近最好，正中（二分构图）次之，贴边最差。"""
    return util.clamp(_piecewise(line_cy, _HORIZON_LINE_POINTS))


def _empty_result(record: ImageRecord) -> dict[str, Any]:
    """空图/坏图的安全降级结果（所有分数 0）。"""
    return {
        "composition": 0.0,
        "saliency": 0.0,
        "subject_ratio": 0.0,
        "color": 0.0,
        "contrast": 0.0,
        "aesthetic_score": 0.0,
        "detail": {
            "centroid": [0.5, 0.5],
            "rule_of_thirds_dist": 1.0,
            "colorfulness": 0.0,
            "sat_mean": 0.0,
            "is_mono": False,
            "saliency_entropy": 0.0,
            "saliency_concentration": 0.0,
            "subject_pct": 0.0,
            "prominence": 0.0,
            "horizon_tilt": 0.0,
        },
    }


def analyze(record: ImageRecord, img: "Any", cfg: Config) -> dict[str, Any]:
    """对已解码的 RGB 图做审美构图评分（纯启发式、离线）。

    参数：
        record: 图片记录（本模块只读取，不写字段）。
        img: ``PIL.Image.Image``，EXIF 已转正、RGB、长边 <= cfg.analyze_max_side。
        cfg: 运行配置；``cfg.saliency_grid`` 控制显著图降采样网格（默认 16）。

    返回 dict（除 detail 外均为 0-100 的 float）：
        composition: 构图分（显著性质心到三分点/中心的距离，无明确主体时取中性）。
        saliency: 显著性分（显著图峰值相对背景的突出程度 × 绝对强度）。
        subject_ratio: 主体占比适宜度分（主体太大/太小都扣分）。
        color: 色彩分（色彩丰富度 + 饱和度；黑白照片改按灰度层次评）。
        contrast: 对比度分（灰度标准差）。
        aesthetic_score: 以上加权总分。
        detail: 原始指标 dict——
            centroid: 显著性质心 [cx, cy]（归一化 0-1）；
            rule_of_thirds_dist: 质心到最近三分点的欧氏距离（归一化坐标）；
            colorfulness: Hasler-Süsstrunk 色彩丰富度原始值；
            sat_mean: 平均饱和度（0-1）；
            is_mono: 是否判定为黑白照片（改按灰度熵评色彩分）；
            saliency_entropy: 显著图网格分布的归一化熵（0-1，越集中越小）；
            subject_pct: 显著度 >= 峰值一半的网格占比（0-1）；
            prominence: 显著图峰值相对背景均值的突出程度（0-1）；
            horizon_tilt: 检测到的地平线倾斜角度（度，0 表示水平或没检测到）。
    """
    try:
        arr, gray = _work_arrays(img)
    except Exception:  # noqa: BLE001 - 坏图降级为 0 分，不中断整批
        return _empty_result(record)
    if arr.ndim != 3 or arr.shape[0] < 2 or arr.shape[1] < 2:
        return _empty_result(record)

    try:
        grid = int(getattr(cfg, "saliency_grid", _DEFAULT_GRID) or _DEFAULT_GRID)
    except (TypeError, ValueError):
        grid = _DEFAULT_GRID
    grid = max(4, min(64, grid))

    sm = _saliency_map(arr, gray)
    metrics = _saliency_metrics(sm, grid)

    cx = metrics["cx"]
    cy = metrics["cy"]
    saliency = metrics["saliency"]
    composition, d_thirds = _composition_score(cx, cy, saliency)

    # 显著图质心法看不见地平线：横穿画面的线质心就在中心附近，歪斜甚至让质心更靠近
    # 中心（实测倾斜 30° 反而多拿 10 分）。所以单独找「长分界线」：
    #   - 水平（<= 2 度）→ 按线的位置评构图（风景摄影的三分法：地平线在 1/3 或 2/3 最好）；
    #   - 歪了 → 在这个基准上打折（2 度开始，15 度打满 0.55 折）——歪地平线是硬伤，
    #     而「故意斜构图」的照片通常没有贯穿画面且两侧是不同区域的长线，不会误伤。
    horizon_tilt = 0.0
    line = _horizon_line(gray)
    if line is not None:
        phi, line_cy = line
        horizon_tilt = abs(phi)
        line_score = _horizon_composition(line_cy)
        if horizon_tilt <= _TILT_MIN_PHI:
            if abs(line_cy - cy) < 0.12:
                # 主体就是这条分界线（风景/海平面）：按线的位置评，而不是按质心到
                # 画面中心的距离——否则「地平线正好在中间」会因为质心在中心拿满 100 分，
                # 比三分法构图还高，这是错的。
                composition = line_score
            else:
                composition = max(composition, line_score)
        else:
            t = min(
                1.0,
                (horizon_tilt - _TILT_MIN_PHI) / (_TILT_FULL_PHI - _TILT_MIN_PHI),
            )
            composition = line_score * (1.0 - (1.0 - _TILT_MIN_FACTOR) * t)

    subject_pct = metrics["subject_pct"]
    if saliency < _SUBJECT_MIN_SALIENCY:
        # 没有明确主体：占比无意义，直接记 0，避免均匀纹理图靠占比拿分
        subject_ratio = 0.0
        subject_pct = 0.0
    else:
        subject_ratio = util.clamp(_piecewise(subject_pct, _SUBJECT_PCT_POINTS))
        if saliency >= _SUBJECT_STRONG_SALIENCY:
            # 显著度高 = 画面有明确主体，单看占比网格容易因大主体被压平而误判成
            # 「没有主体」，给中性保底分（见常量处的说明）。
            subject_ratio = max(subject_ratio, _SUBJECT_SALIENT_MIN_SCORE)

    color, colorfulness, sat_mean, is_mono = _color_score(arr, gray)
    contrast = util.clamp(float(gray.std()) * _CONTRAST_GAIN)

    scores = {
        "composition": composition,
        "saliency": saliency,
        "subject_ratio": subject_ratio,
        "color": color,
        "contrast": contrast,
    }
    aesthetic_score = sum(scores[k] * wt for k, wt in _AESTHETIC_WEIGHTS.items())

    return {
        "composition": round(util.clamp(scores["composition"]), 2),
        "saliency": round(util.clamp(scores["saliency"]), 2),
        "subject_ratio": round(util.clamp(scores["subject_ratio"]), 2),
        "color": round(util.clamp(scores["color"]), 2),
        "contrast": round(util.clamp(scores["contrast"]), 2),
        "aesthetic_score": round(util.clamp(aesthetic_score), 2),
        "detail": {
            "centroid": [round(cx, 4), round(cy, 4)],
            "rule_of_thirds_dist": round(max(0.0, d_thirds), 4),
            "colorfulness": round(colorfulness, 2),
            "sat_mean": round(sat_mean, 4),
            "is_mono": is_mono,
            "saliency_entropy": round(metrics["entropy"], 4),
            "saliency_concentration": round(float(metrics.get("concentration", 0.0)), 4),
            "subject_pct": round(subject_pct, 4),
            "prominence": round(metrics["prominence"], 4),
            "horizon_tilt": round(horizon_tilt, 1),
        },
    }
