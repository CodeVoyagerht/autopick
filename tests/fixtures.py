# -*- coding: utf-8 -*-
"""合成测试图生成器（测试不依赖用户磁盘上的真实图片）。

所有函数都返回 PIL.Image（RGB）或 (Image, Image) 元组；需要落盘的用 write()。
设计目标：
  - make_checker / make_blurred：验证「清晰度」打分的方向性；
  - make_solid / make_dark / make_gradient：验证「曝光」；
  - make_scene / make_subject_at：验证「构图/显著性」（主体位置可控）；
  - make_similar_pair / make_different_pair：验证「去重」。
"""
from __future__ import annotations

import math
import os
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

RESAMPLING = Image.Resampling.LANCZOS


def make_uniform_subject(size: int = 512, pct: float = 0.5) -> Image.Image:
    """渐变背景 + 居中纯色圆形主体，主体面积约占画面 pct%（0-1）。

    主体内部没有纹理，用来验证「显著图只抓到边缘、主体占比被低估」这类问题。
    """
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    bg = np.stack(
        [190.0 + 25.0 * yy / size, 195.0 + 20.0 * xx / size, np.full_like(xx, 205.0)],
        axis=-1,
    )
    im = _to_img(bg)
    r = size * math.sqrt(max(pct, 0.0) / math.pi)
    c = size / 2.0
    ImageDraw.Draw(im).ellipse([c - r, c - r, c + r, c + r], fill=(170, 70, 55))
    return im


def _to_img(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


def make_checker(size: int = 512, cell: int = 8) -> Image.Image:
    """高频棋盘格：清晰度应显著高于模糊图。"""
    ys, xs = np.mgrid[0:size, 0:size]
    checker = ((ys // cell) + (xs // cell)) % 2
    v = np.where(checker == 1, 235.0, 20.0).astype(np.float32)
    return _to_img(np.dstack([v, v, v]))


def make_blurred(im: Image.Image, radius: float = 8.0) -> Image.Image:
    """高斯模糊（模拟对焦失败/手抖）。"""
    return im.filter(ImageFilter.GaussianBlur(radius=radius))


def make_gradient(size: int = 512) -> Image.Image:
    """横向渐变（正常曝光、低细节）。"""
    g = np.linspace(0, 255, size, dtype=np.float32)
    r = np.tile(g[None, :], (size, 1))
    b = np.tile(g[:, None], (1, size))
    return _to_img(np.dstack([r, np.full((size, size), 120.0, np.float32), b]))


def make_solid(size: int = 512, color: tuple[int, int, int] = (255, 255, 255)) -> Image.Image:
    """纯色图（用于过曝/欠曝测试）。"""
    arr = np.zeros((size, size, 3), dtype=np.float32)
    arr[..., 0], arr[..., 1], arr[..., 2] = color
    return _to_img(arr)


def make_flat(size: int = 512) -> Image.Image:
    """中灰平图：无主体、无对比。"""
    return make_solid(size, (128, 128, 128))


def make_dark(size: int = 512) -> Image.Image:
    """欠曝：接近纯黑。"""
    return make_solid(size, (8, 8, 10))


def make_overexposed(size: int = 512) -> Image.Image:
    """过曝：接近纯白。"""
    return make_solid(size, (252, 252, 250))


def make_noisy(size: int = 512, sigma: float = 45.0, seed: int = 7) -> Image.Image:
    """高噪点图：干净度分应偏低。"""
    rng = np.random.default_rng(seed)
    arr = rng.normal(128.0, sigma, (size, size, 3))
    return _to_img(arr)


def make_scene(
    seed: int = 0,
    size: int = 512,
    subject_pos: tuple[float, float] = (0.5, 0.5),
    subject_r: float = 0.12,
) -> Image.Image:
    """模拟照片：天空-地面渐变 + 轻微纹理 + 一个高饱和主体圆。

    subject_pos 为归一化坐标 (x, y)，可精确控制主体位置以测试构图打分。
    """
    rng = np.random.default_rng(seed)
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float32)
    t = ys / float(size)
    base = np.stack(
        [
            110.0 + 70.0 * (1.0 - t),   # R：上方暖
            150.0 + 55.0 * (1.0 - t),   # G
            205.0 - 55.0 * t,           # B：上方更蓝
        ],
        axis=-1,
    )
    base += rng.normal(0.0, 5.0, (size, size, 3))

    cx, cy = subject_pos[0] * size, subject_pos[1] * size
    r = max(4.0, subject_r * size)
    dist = np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2).astype(np.float32)
    mask = np.clip((r - dist) / max(1.0, r * 0.25), 0.0, 1.0)[..., None]
    subject = np.array([235.0, 85.0, 40.0], dtype=np.float32)
    base = base * (1.0 - mask) + subject * mask
    return _to_img(base)


def make_subject_at(size: int = 512, x: float = 0.5, y: float = 0.5) -> Image.Image:
    """主体放在指定归一化位置（用于三分法/构图测试）。"""
    return make_scene(seed=1, size=size, subject_pos=(x, y))


def make_horizon(size: int = 512, cy_frac: float = 1.0 / 3.0,
                 angle_deg: float = 0.0, seed: int = 0) -> Image.Image:
    """生成「天空 / 地面 + 长分界线」的合成风景图。

    ``cy_frac`` 控制地平线高度（1/3 = 三分法，0.5 = 正中二分）；
    ``angle_deg`` 控制倾斜（0 = 水平，正数 = 顺时针歪）。
    """
    h = size
    w = int(round(size * 4.0 / 3.0))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w / 2.0, h * cy_frac
    t = float(np.tan(np.radians(angle_deg)))
    d = (yy - cy) - t * (xx - cx)
    sky = np.array([150.0, 190.0, 230.0], dtype=np.float32)
    ground = np.array([95.0, 135.0, 75.0], dtype=np.float32)
    arr = np.where((d < 0)[..., None], sky, ground)
    rng = np.random.default_rng(seed)
    return _to_img(arr + rng.normal(0.0, 6.0, arr.shape).astype(np.float32))


def make_similar_pair(size: int = 512, seed: int = 0) -> tuple[Image.Image, Image.Image]:
    """同一张图 + 轻微亮度/噪点扰动：应被去重判为相似。"""
    base = make_scene(seed=seed, size=size)
    arr = np.asarray(base, dtype=np.float32)
    rng = np.random.default_rng(seed + 1000)
    arr2 = arr + rng.normal(0.0, 2.5, arr.shape) + 3.0
    return base, _to_img(arr2)


def make_different_pair(size: int = 512) -> tuple[Image.Image, Image.Image]:
    """两张明显不同的图：应分到不同组。"""
    a = make_scene(seed=2, size=size, subject_pos=(0.22, 0.24), subject_r=0.10)
    b = make_scene(seed=3, size=size, subject_pos=(0.78, 0.76), subject_r=0.22)
    return a, b


def write(img: Image.Image, path: str) -> str:
    """保存为 PNG（无损，避免 JPEG 压缩影响哈希测试）。"""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    img.save(path, format="PNG")
    return path


def temp_dir(prefix: str = "autopick_test_") -> str:
    return tempfile.mkdtemp(prefix=prefix)


def make_all(tmpdir: str | None = None) -> dict[str, str]:
    """一次性生成常用 fixture 图片并落盘，返回 name -> path。"""
    d = tmpdir or temp_dir()

    checker = make_checker(512, cell=8)
    blurred = make_blurred(checker, radius=8.0)
    scene_center = make_subject_at(512, 0.5, 0.5)
    scene_thirds = make_subject_at(512, 1.0 / 3.0, 1.0 / 3.0)
    scene_corner = make_subject_at(512, 0.08, 0.08)
    sim_a, sim_b = make_similar_pair(512, seed=5)
    diff_a, diff_b = make_different_pair(512)

    items = {
        "checker": checker,
        "blurred": blurred,
        "gradient": make_gradient(512),
        "white": make_solid(512, (255, 255, 255)),
        "dark": make_dark(512),
        "flat": make_flat(512),
        "noisy": make_noisy(512),
        "scene_center": scene_center,
        "scene_thirds": scene_thirds,
        "scene_corner": scene_corner,
        "similar_a": sim_a,
        "similar_b": sim_b,
        "different_a": diff_a,
        "different_b": diff_b,
    }
    out: dict[str, str] = {}
    for name, img in items.items():
        out[name] = write(img, os.path.join(d, f"{name}.png"))
    return out
