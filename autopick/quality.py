# -*- coding: utf-8 -*-
"""技术质量评分（接口见 docs/CONTRACT.md 3.1，worker A 实现）。

只依赖标准库 + numpy + Pillow，纯离线、无第三方视觉库。评分维度：

- ``sharpness``：清晰度。先把灰度图统一缩放到**短边 512**，再算 3x3 Laplacian
  方差，用 log10 单调映射到 0-100，保证不同分辨率 / 不同分析尺寸下可比；
- ``exposure``：曝光。灰度 >250 的过曝占比、<5 的欠曝占比，加上平均亮度
  偏离理想区间（90-160）的惩罚；
- ``resolution``：分辨率。按**原始**像素数（record.width*height，缺失时用解码尺寸）
  做对数映射，>=2MP 满分；
- ``contrast``：对比度。灰度 RMS（标准差）线性映射；
- ``noise``：干净度。1/4 降采样再双线性上采样得到高频残差，残差越小分越高；
- ``tech_score``：以上加权总分。

所有子分与 ``tech_score`` 都是 0-100 的 float；``detail`` 保留原始指标，
字段含义见 ``analyze`` 的 docstring。异常/极小图会安全降级，不抛异常。

性能实现要点：灰度转换、亮度直方图、缩放都交给 Pillow 的 C 实现，
曝光/对比度所需的均值、标准差、过曝/欠曝占比全部由 256 桶直方图精确推出，
避免在百万像素图上做多次 numpy 全量归约。
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from PIL import Image

from . import util
from .config import Config
from .models import ImageRecord

# ---- 锐度 ----
_SHARP_SHORT_SIDE = 512       # 锐度计算的统一短边（契约硬要求）
_SHARP_MAX_LONG_SIDE = 2048   # 极端全景兜底：长边不超过该值，避免上采样爆像素
# Laplacian 方差 -> 分数：**方差本身**（不是 log10 值）按对数映射到 0-100。
# 方差 6 左右 ≈ 明显糊（512 短边尺度上 2-3px 模糊），方差 700 以上 ≈ 清晰。
# 注意：这个量天然依赖画面细节密度——细节丰富的图（树叶、微距）方差本来就高，
# 大面积平滑的图（天空、纯色背景）即使完全合焦也偏低，属于已知边界。
_SHARP_VAR_LO = 6.0
_SHARP_VAR_HI = 700.0

# ---- 曝光 ----
_IDEAL_LUMA = (90.0, 160.0)   # 理想平均亮度区间
_OVER_LUMA = 250.0            # 过曝像素灰度阈值
_UNDER_LUMA = 5.0             # 欠曝像素灰度阈值
_OVER_START = 0.02            # 过曝占比超过该值开始扣分
_OVER_SPAN = 0.30             # 占比再增加 0.30 扣满 65 分
_UNDER_START = 0.02
_UNDER_SPAN = 0.30
_MEAN_PENALTY = 55.0          # 平均亮度偏离理想区间的最大扣分
_BRIGHT_MIN = 120.0           # 99% 分位灰度超过此值算「画面有亮部」
_BRIGHT_SPAN = 120.0          # 亮部水平到 240 时暗端救济满
_DARK_STYLE_RELIEF = 0.75     # 有亮部时暗端惩罚最多减 75%（夜景/低调不算欠曝）

# ---- 分辨率 ----
_RES_MP_LO = 0.10             # 0.10MP 时约 0 分
_RES_MP_FULL = 2.0            # 2MP 及以上满分

# ---- 对比度 / 噪声 ----
_CONTRAST_GAIN = 1.4          # 灰度标准差 -> 分数（std≈71 满分）
_NOISE_SIGMA_FREE = 2.0       # 残差 std 在该值以内不扣分
_NOISE_SIGMA_PENALTY = 2.0    # 残差 std 每超 1 扣 2 分
# 噪声会抬高 Laplacian 方差：锐度按噪声水平打折，避免高 ISO 噪点图被算成"超清晰"。
# 每超 1 个 sigma 扣 10%，最低保 40%（真实细节再差也不至于归零）。
_SHARP_NOISE_DECAY = 0.10
_SHARP_NOISE_MIN_FACTOR = 0.40
_SHARP_NOISE_PURITY = 0.60     # 校正后噪声 / 原始残差 ≥ 此值才算「残差基本是噪声」
# 残差空间自相关超过 _NOISE_CORR_LO 说明有结构（纹理/边缘），越高越不像噪声；
# 到 _NOISE_CORR_HI 时这部分残差完全不算噪声。
_NOISE_CORR_LO = 0.30
_NOISE_CORR_HI = 0.60

# 直方图桶位（L 模式固定 0-255）
_LEVELS = np.arange(256, dtype=np.float64)
_OVER_BIN = int(math.ceil(_OVER_LUMA))      # 灰度 > 250 从 251 开始统计
_UNDER_BIN = int(math.ceil(_UNDER_LUMA))    # 灰度 < 5 的桶位数量

# 技术总分权重（合计 1.0）
_TECH_WEIGHTS: dict[str, float] = {
    "sharpness": 0.32,
    "exposure": 0.25,
    "resolution": 0.15,
    "contrast": 0.13,
    "noise": 0.15,
}


def _log_map(value: float, lo: float, hi: float) -> float:
    """把正数 value 按 log10 单调映射到 0-100（lo/hi 为实际值的上下界）。"""
    if value <= 0.0 or lo <= 0.0 or hi <= lo:
        return 0.0
    t = (np.log10(value) - np.log10(lo)) / (np.log10(hi) - np.log10(lo))
    return util.clamp(float(t) * 100.0)


def _gray_stats(gray_img: Image.Image) -> tuple[float, float, float, float, float]:
    """用 256 桶直方图精确求 (平均亮度, 灰度标准差, 过曝占比, 欠曝占比, 亮部水平)。

    亮部水平取 99% 分位灰度：用来区分「暗调但有高光」（夜景灯光、低调人像）和
    「整体欠曝」——前者是刻意压暗，不该按欠曝重罚。
    """
    hist = np.asarray(gray_img.histogram(), dtype=np.float64)
    total = float(hist.sum())
    if total <= 0.0:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    mean = float((hist * _LEVELS).sum() / total)
    var = float((hist * _LEVELS * _LEVELS).sum() / total) - mean * mean
    std = math.sqrt(var) if var > 0.0 else 0.0
    over_ratio = float(hist[_OVER_BIN + 1:].sum() / total) if _OVER_BIN + 1 < hist.size else 0.0
    under_ratio = float(hist[:_UNDER_BIN].sum() / total)
    cum = np.cumsum(hist)
    bright = float(min(_LEVELS.size - 1, int(np.searchsorted(cum, total * 0.99))))
    return mean, std, over_ratio, under_ratio, bright


def _gray_small(gray_img: Image.Image) -> tuple[np.ndarray, int]:
    """把灰度图缩放到短边 512，返回 (float32 灰度图, 实际计算分辨率的长边)。

    极端全景（缩放后长边会超过 ``_SHARP_MAX_LONG_SIDE``）时优先保证长边上限，
    此时短边会小于 512，属于可接受的兜底。缩小用 BOX（等价区域平均，快），
    放大用 BILINEAR。
    """
    w, h = gray_img.size
    if w < 1 or h < 1:
        return np.zeros((0, 0), dtype=np.float32), 0
    long_side = max(w, h)
    scale = _SHARP_SHORT_SIDE / float(min(w, h))
    if long_side * scale > _SHARP_MAX_LONG_SIDE:
        scale = _SHARP_MAX_LONG_SIDE / float(long_side)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    actual_long = max(nw, nh)
    small = gray_img if (nw, nh) == (w, h) else gray_img.resize(
        (nw, nh), resample=Image.BOX if scale < 1.0 else Image.BILINEAR
    )
    return np.asarray(small, dtype=np.float32), actual_long


def _laplacian(gray: np.ndarray) -> np.ndarray:
    """3x3 四邻域 Laplacian：[[0,1,0],[1,-4,1],[0,1,0]]，返回 (H-2, W-2)。"""
    lap = gray[1:-1, 2:] + gray[1:-1, :-2]
    lap += gray[2:, 1:-1]
    lap += gray[:-2, 1:-1]
    lap -= 4.0 * gray[1:-1, 1:-1]
    return lap


def _sharpness_score(gray_small: np.ndarray) -> tuple[float, float]:
    """在短边 512 的灰度图上算 Laplacian 方差并归一化，返回 (分数, 方差)。"""
    if gray_small.shape[0] < 3 or gray_small.shape[1] < 3:
        return 0.0, 0.0
    lap = _laplacian(gray_small)
    var = float(lap.var())
    return _log_map(var, _SHARP_VAR_LO, _SHARP_VAR_HI), var


def _exposure_score(
    mean_luma: float, over_ratio: float, under_ratio: float, bright_level: float = 0.0
) -> float:
    """曝光分：过曝/欠曝占比 + 平均亮度偏离惩罚，0-100。

    暗端的惩罚看「有没有亮部」：夜景、低调人像整体暗但 99% 分位很高（灯光/高光），
    说明是刻意压暗而不是欠曝，惩罚最多减到 25%。纯欠曝（没有亮部）照旧重罚。
    """
    over_pen = 65.0 * min(1.0, max(0.0, (over_ratio - _OVER_START) / _OVER_SPAN))
    under_pen = 65.0 * min(1.0, max(0.0, (under_ratio - _UNDER_START) / _UNDER_SPAN))

    lo, hi = _IDEAL_LUMA
    if mean_luma < lo:
        deficit = min(1.0, (lo - mean_luma) / lo)
        headroom = min(1.0, max(0.0, (bright_level - _BRIGHT_MIN) / _BRIGHT_SPAN))
        mean_pen = _MEAN_PENALTY * deficit * (1.0 - _DARK_STYLE_RELIEF * headroom)
    elif mean_luma > hi:
        mean_pen = _MEAN_PENALTY * min(1.0, (mean_luma - hi) / (255.0 - hi))
    else:
        mean_pen = 0.0
    return util.clamp(100.0 - over_pen - under_pen - mean_pen)


def _resolution_score(pixels: int) -> float:
    """分辨率分：像素数对数映射，<0.1MP 接近 0，>=2MP 满分。"""
    if pixels <= 0:
        return 0.0
    mp = pixels / 1_000_000.0
    if mp >= _RES_MP_FULL:
        return 100.0
    return _log_map(mp, _RES_MP_LO, _RES_MP_FULL)


def _resid_autocorr(resid: np.ndarray, dx: int, dy: int) -> float:
    """残差图在 (dx,dy) 位移下的归一化自相关，0 表示随机（无结构）。"""
    a = resid[2:-2, 2:-2]
    b = resid[2 + dy : resid.shape[0] - 2 + dy, 2 + dx : resid.shape[1] - 2 + dx]
    a = a - a.mean()
    b = b - b.mean()
    den = float(np.sqrt((a * a).sum()) * np.sqrt((b * b).sum()))
    return float((a * b).sum() / den) if den > 1e-9 else 0.0


def _noise_sigma(gray_small: np.ndarray) -> tuple[float, float]:
    """估计像素级噪声，返回 (结构校正后的噪声 std, 原始残差 std)。

    噪声是高频成分：1/4 降采样再放大回来与原图相减，残差主要来自像素级噪声
    与极细纹理。但细密纹理（百叶窗、栅栏、草地）的中高频结构也会落进残差，
    直接当噪声会冤枉正常照片——所以再看残差的空间自相关：随机噪声相邻像素
    不相关（|corr|≈0.2），有结构的纹理沿纹理方向强相关（|corr|→1）。
    相关性高时按比例把残差从"噪声"里剔掉。
    """
    h, w = gray_small.shape
    if h < 8 or w < 8:
        return 0.0, 0.0
    im = Image.fromarray(np.clip(gray_small, 0.0, 255.0).astype(np.uint8))
    small = im.resize((max(1, w // 4), max(1, h // 4)), Image.BILINEAR)
    up = np.asarray(small.resize((w, h), Image.BILINEAR), dtype=np.float32)
    resid = gray_small - up
    raw = float(resid.std())

    corr = max(abs(_resid_autocorr(resid, 1, 0)), abs(_resid_autocorr(resid, 0, 1)))
    structure = min(1.0, max(0.0, (corr - _NOISE_CORR_LO) / (_NOISE_CORR_HI - _NOISE_CORR_LO)))
    return raw * (1.0 - structure), raw


def _empty_result(record: ImageRecord, cfg: Config) -> dict[str, Any]:
    """空图/坏图的安全降级结果（所有分数 0）。"""
    w = int(getattr(record, "width", 0) or 0)
    h = int(getattr(record, "height", 0) or 0)
    return {
        "sharpness": 0.0,
        "exposure": 0.0,
        "resolution": 0.0,
        "contrast": 0.0,
        "noise": 0.0,
        "tech_score": 0.0,
        "detail": {
            "laplacian_var": 0.0,
            "mean_luma": 0.0,
            "over_ratio": 0.0,
            "under_ratio": 0.0,
            "width": w,
            "height": h,
            "pixels": max(0, w * h),
            "scale": 0,
            "noise_sigma": 0.0,
            "noise_sigma_raw": 0.0,
            "sharpness_noise_factor": 1.0,
        },
    }


def analyze(record: ImageRecord, img: "Any", cfg: Config) -> dict[str, Any]:
    """对已解码的 RGB 图做技术质量评分。

    参数：
        record: 图片记录（只用 width/height 取原始分辨率；缺失时退回解码尺寸）。
        img: ``PIL.Image.Image``，EXIF 已转正、RGB、长边 <= cfg.analyze_max_side。
        cfg: 运行配置（本模块当前不需要额外参数，保留签名一致）。

    返回 dict（除 detail 外均为 0-100 的 float）：
        sharpness: 清晰度分（短边 512 上的 Laplacian 方差 log 映射）。
        exposure: 曝光分（过曝/欠曝占比 + 平均亮度偏离）。
        resolution: 分辨率分（原始像素数对数映射）。
        contrast: 对比度分（灰度 RMS）。
        noise: 干净度分（高频残差越小越高）。
        tech_score: 以上加权总分。
        detail: 原始指标 dict——
            laplacian_var: 短边 512 灰度图上的 Laplacian 方差；
            mean_luma: 平均亮度（0-255）；
            over_ratio: 灰度 >250 的像素占比；
            under_ratio: 灰度 <5 的像素占比；
            width/height/pixels: 原始视觉尺寸与像素数；
            scale: 清晰度实际计算分辨率的长边；
            noise_sigma: 噪声残差标准差。
    """
    try:
        gray_img = img.convert("L")
    except Exception:  # noqa: BLE001 - 坏图降级为 0 分，不中断整批
        return _empty_result(record, cfg)
    w, h = gray_img.size
    if w < 1 or h < 1:
        return _empty_result(record, cfg)

    # 分辨率使用原始视觉尺寸（record 可能来自解码前的扫描阶段）
    width = int(getattr(record, "width", 0) or 0) or w
    height = int(getattr(record, "height", 0) or 0) or h
    pixels = width * height

    # 曝光 / 对比度：一张 256 桶直方图精确推出均值、标准差、过曝/欠曝占比、亮部水平
    mean_luma, std_luma, over_ratio, under_ratio, bright_level = _gray_stats(gray_img)
    exposure = _exposure_score(mean_luma, over_ratio, under_ratio, bright_level)
    contrast = util.clamp(std_luma * _CONTRAST_GAIN)

    # 锐度 / 噪声在统一的短边 512 图上计算，保证跨分辨率可比
    gray_small, scale = _gray_small(gray_img)
    sharpness, lap_var = _sharpness_score(gray_small)
    sigma, sigma_raw = _noise_sigma(gray_small)
    noise = util.clamp(100.0 - max(0.0, sigma - _NOISE_SIGMA_FREE) * _NOISE_SIGMA_PENALTY)

    # 像素级噪声会直接抬高 Laplacian 方差（高 ISO 噪点图会被算成"超清晰"），
    # 所以噪声明显时按噪声水平给锐度打折。只在「残差基本就是噪声」（纯度 ≥ 0.6）
    # 时打折——真实照片的细节残差自相关高、纯度低，不会被误伤。
    sharp_factor = 1.0
    if sigma > _NOISE_SIGMA_FREE and sigma_raw > 1e-6:
        purity = sigma / sigma_raw
        if purity >= _SHARP_NOISE_PURITY:
            sharp_factor = max(
                _SHARP_NOISE_MIN_FACTOR, 1.0 - _SHARP_NOISE_DECAY * (sigma - _NOISE_SIGMA_FREE)
            )
            sharpness = util.clamp(sharpness * sharp_factor)

    resolution = _resolution_score(pixels)

    scores = {
        "sharpness": sharpness,
        "exposure": exposure,
        "resolution": resolution,
        "contrast": contrast,
        "noise": noise,
    }
    tech_score = sum(scores[k] * wt for k, wt in _TECH_WEIGHTS.items())

    return {
        "sharpness": round(scores["sharpness"], 2),
        "exposure": round(scores["exposure"], 2),
        "resolution": round(scores["resolution"], 2),
        "contrast": round(scores["contrast"], 2),
        "noise": round(scores["noise"], 2),
        "tech_score": round(util.clamp(tech_score), 2),
        "detail": {
            "laplacian_var": round(lap_var, 3),
            "mean_luma": round(mean_luma, 2),
            "bright_level": round(bright_level, 1),
            "over_ratio": round(over_ratio, 5),
            "under_ratio": round(under_ratio, 5),
            "width": width,
            "height": height,
            "pixels": pixels,
            "scale": scale,
            "noise_sigma": round(sigma, 3),
            "noise_sigma_raw": round(sigma_raw, 3),
            "sharpness_noise_factor": round(sharp_factor, 3),
        },
    }


def analyze_path(path: str, cfg: Config) -> dict[str, Any]:
    """便捷入口：内部用 util.load_image 解码后再 analyze（失败抛异常由调用方兜底）。"""
    from .util import load_image

    loaded = load_image(path, cfg.analyze_max_side)
    rec = ImageRecord(path=path, width=loaded.width, height=loaded.height, fmt=loaded.fmt)
    return analyze(rec, loaded.image, cfg)
