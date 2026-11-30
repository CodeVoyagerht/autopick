# -*- coding: utf-8 -*-
"""公共工具：图像加载 / EXIF / 目录遍历 / 日志 / 小函数。

约定：只依赖标准库 + numpy + Pillow，不做任何网络或子进程调用。
"""
from __future__ import annotations

import datetime as _dt
import io
import logging
import os
import re
import sys
import time
from dataclasses import dataclass
from typing import Any, Iterable, Iterator

import numpy as np
from PIL import Image, ImageOps

from .raw import RAW_EXTS, extract_preview, raw_label

Image.MAX_IMAGE_PIXELS = 400_000_000  # 放宽超大图限制，避免 4 亿像素以下被拒


# --------------------------------------------------------------------------- #
# 日志
# --------------------------------------------------------------------------- #
def setup_logging(verbose: bool = False) -> logging.Logger:
    logger = logging.getLogger("autopick")
    if logger.handlers:
        return logger
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    h = logging.StreamHandler(sys.stderr)
    h.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    logger.addHandler(h)
    return logger


log = logging.getLogger("autopick")


# --------------------------------------------------------------------------- #
# 图像加载
# --------------------------------------------------------------------------- #
@dataclass
class LoadedImage:
    """一次解码的结果：转正后的分析图 + 原始元信息。"""

    image: Image.Image        # RGB，EXIF 已转正，长边 <= max_side
    width: int                # 转正后的原始宽
    height: int               # 转正后的原始高
    fmt: str
    exif_date: str | None = None
    time_ts: float | None = None
    orientation: int | None = None


def _parse_exif_datetime(im: Image.Image) -> tuple[str | None, float | None]:
    """读取 EXIF DateTimeOriginal，返回 (原样字符串, epoch 秒)。"""
    try:
        exif = im.getexif()
    except Exception:
        return None, None
    if not exif:
        return None, None
    raw = None
    try:
        # 0x9003 = DateTimeOriginal，0x0132 = DateTime
        raw = exif.get(0x9003) or exif.get(0x0132)
    except Exception:
        raw = None
    if not raw:
        return None, None
    s = str(raw).strip()
    ts = None
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y:%m:%d %H:%M", "%Y-%m-%d %H:%M:%S"):
        try:
            dt = _dt.datetime.strptime(s[:19], fmt)
            ts = dt.timestamp()
            break
        except ValueError:
            continue
    return s, ts


def _to_rgb8(im: Image.Image) -> Image.Image:
    """把任意 PIL 图像安全转成 8-bit RGB。

    直接对 16-bit / 32-bit / 浮点图调用 convert("RGB") 会把 >255 的值截断成
    黑或白（实测 16-bit 灰度 PNG 会整张变纯白：tech 24 分、sharpness 0、phash
    全 0）。这里先按位深归一化到 8-bit 灰度，再转 RGB。
    """
    mode = im.mode
    if mode in ("I;16", "I;16B", "I;16L"):
        arr = np.asarray(im, dtype=np.float64) / 257.0  # 16-bit 满量程 -> 0-255
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L").convert("RGB")
    if mode in ("I", "F"):
        arr = np.asarray(im, dtype=np.float64)
        lo, hi = float(arr.min()), float(arr.max())
        if hi > lo:
            arr = (arr - lo) / (hi - lo) * 255.0
        else:
            arr = np.zeros_like(arr)
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L").convert("RGB")
    if mode == "RGB":
        return im.copy()
    return im.convert("RGB")


def _load_raw_preview(path: str, max_side: int, ext: str) -> LoadedImage:
    """RAW 解码：取内嵌 JPEG 预览当分析图。

    拿到的预览通常比 RAW 满幅小（相机预览常见 1600-6000px），所以
    ``width/height`` 记的是**预览尺寸**；配对到同名 JPG 时走 JPG 那条路，
    尺寸就是全幅的。
    """
    blob = extract_preview(path, min_side=480)
    if blob is None:
        raise ValueError(
            f"RAW 里没有可用的内嵌 JPEG 预览（{raw_label(ext)}）；"
            "把同一次拍摄的 JPG 放在一起，程序会优先用 JPG 评分。"
        )
    with Image.open(io.BytesIO(blob)) as im:
        orig_w, orig_h = im.size
        exif_date, time_ts = _parse_exif_datetime(im)
        try:
            orientation = im.getexif().get(0x0112)
        except Exception:
            orientation = None
        im2 = ImageOps.exif_transpose(im)
        if im2 is None:
            im2 = im
        if (orientation or 1) in (5, 6, 7, 8):
            w, h = orig_h, orig_w
        else:
            w, h = orig_w, orig_h
        rgb = _to_rgb8(im2)
        rgb.thumbnail((max_side, max_side), Image.LANCZOS)
    return LoadedImage(
        image=rgb,
        width=w,
        height=h,
        fmt=f"RAW:{raw_label(path)}",
        exif_date=exif_date,
        time_ts=time_ts,
        orientation=orientation,
    )


def load_image(path: str, max_side: int = 1024) -> LoadedImage:
    """解码图片：EXIF 转正 -> RGB -> 缩放到长边 max_side。

    JPEG 会用 draft 先按 1/2、1/4 解码加速（大图明显），随后精确缩放。
    RAW 走内嵌 JPEG 预览（本机没有 rawpy），见 ``raw.extract_preview``。
    解码失败抛异常，由调用方转成 error 记录。
    """
    ext = os.path.splitext(path)[1].lower()
    if ext in RAW_EXTS:
        return _load_raw_preview(path, max_side, ext)

    with Image.open(path) as im:
        fmt = (im.format or "").upper()
        # draft() 会把 im.size 改写成降采样后的尺寸，所以原始尺寸必须在它之前取。
        orig_w, orig_h = im.size
        exif_date, time_ts = _parse_exif_datetime(im)
        try:
            orientation = im.getexif().get(0x0112)
        except Exception:
            orientation = None

        # 让 JPEG 解码器先做粗缩放（仅对 JPEG 有效）
        try:
            im.draft("RGB", (max_side, max_side))
        except Exception:
            pass

        im2 = ImageOps.exif_transpose(im)  # 应用 EXIF 方向
        if im2 is None:  # 极老版本兜底
            im2 = im
        # 视觉尺寸 = EXIF 方向 5-8（旋转 90°）时宽高互换。
        # 不能用 im2.size：draft 之后它是降采样尺寸，会让 5000×5000 记成 1250×1250，
        # 进而让 quality 的分辨率子分把高像素机拍的照片判成低分辨率。
        if (orientation or 1) in (5, 6, 7, 8):
            w, h = orig_h, orig_w
        else:
            w, h = orig_w, orig_h
        rgb = _to_rgb8(im2)
        # 缩到分析尺寸（长边）
        rgb.thumbnail((max_side, max_side), Image.LANCZOS)
    return LoadedImage(
        image=rgb,
        width=w,
        height=h,
        fmt=fmt,
        exif_date=exif_date,
        time_ts=time_ts,
        orientation=orientation,
    )


def image_to_array(im: Image.Image) -> np.ndarray:
    """PIL -> float32 ndarray，形状 (H, W, 3)，取值 0-255。"""
    return np.asarray(im, dtype=np.float32)


def to_gray(arr: np.ndarray) -> np.ndarray:
    """RGB float32 -> 灰度 float32（Rec.601）。"""
    if arr.ndim == 2:
        return arr
    return arr[..., 0] * 0.299 + arr[..., 1] * 0.587 + arr[..., 2] * 0.114


def resize_short_side(im: Image.Image, short: int) -> Image.Image:
    """把图片缩放到短边 = short（用于统一尺度的锐度/哈希分析）。"""
    w, h = im.size
    if w <= 0 or h <= 0:
        return im
    scale = short / float(min(w, h))
    return im.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)


def clamp(v: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return lo if v < lo else hi if v > hi else float(v)


# --------------------------------------------------------------------------- #
# 文件遍历
# --------------------------------------------------------------------------- #
def _match_any(name: str, patterns: Iterable[str]) -> bool:
    for p in patterns:
        if not p:
            continue
        if p in ("*",):
            return True
        # 支持 "*.jpg" 与直接写 "jpg"
        if p.startswith("*."):
            if name.lower().endswith(p[1:].lower()):
                return True
        elif name.lower() == p.lower():
            return True
    return False


def iter_image_files(
    root: str,
    recursive: bool,
    include: list[str] | None = None,
    exclude: list[str] | None = None,
) -> Iterator[str]:
    """遍历目录，产出图片绝对路径。

    ``include`` 是**额外包含**：默认扩展名（``config.IMAGE_EXTS``）始终生效，
    ``include`` 在其之上追加，例如 ``--include "*.heic"`` 仍会扫 jpg/png。想只扫
    某几种格式请改用 ``exclude`` 排除其余格式。

    用 ``os.path.realpath`` 记录已进入的目录：Windows 的 junction / 目录符号链接
    指回祖先目录时，``os.walk`` 默认会一路递归到路径长度上限，把同一张图扫出几十份
    副本。realpath 相同的目录只进入一次。
    """
    from .config import IMAGE_EXTS

    inc = list(include or [])
    exc = list(exclude or [])
    visited: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(root):
        real = os.path.realpath(dirpath)
        if real in visited:
            dirnames[:] = []
            continue
        visited.add(real)
        # 目录排除（按目录名匹配）
        dirnames[:] = sorted(
            d for d in dirnames
            if not _match_any(d, exc) and not d.startswith(".")
        )
        if not recursive:
            dirnames[:] = []
        for fn in sorted(filenames):
            full = os.path.join(dirpath, fn)
            ext = os.path.splitext(fn)[1].lower()
            if ext in IMAGE_EXTS or (inc and _match_any(fn, inc)):
                yield full


# --------------------------------------------------------------------------- #
# 小工具
# --------------------------------------------------------------------------- #
def human_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.1f}{unit}" if unit != "B" else f"{n}{unit}"
        n /= 1024.0
    return f"{n}"


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def safe_filename(name: str) -> str:
    """把任意字符串变成安全的 Windows 文件名片段。"""
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .") or "_"


class Timer:
    def __init__(self, label: str = ""):
        self.label = label
        self.t0 = time.perf_counter()
        self.elapsed = 0.0

    def __enter__(self) -> "Timer":
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.elapsed = time.perf_counter() - self.t0

    def __str__(self) -> str:
        return f"{self.label}{self.elapsed:.2f}s"


def fmt_duration(sec: float) -> str:
    if sec < 60:
        return f"{sec:.1f}s"
    m, s = divmod(int(sec), 60)
    if m < 60:
        return f"{m}m{s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m"


def dumps_json(obj: Any, indent: int | None = None) -> str:
    import json
    return json.dumps(obj, ensure_ascii=False, indent=indent, default=str)
