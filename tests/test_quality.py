# -*- coding: utf-8 -*-
"""quality.py 的单元测试：全部使用 tests/fixtures.py 的合成图。

不依赖用户磁盘上的真实照片；运行方式见 tests/run_tests.py。
"""
from __future__ import annotations

import os
import shutil
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import fixtures as fx

from autopick import quality
from autopick.config import Config
from autopick.models import ImageRecord

_CFG = Config()
_SCORE_KEYS = ("sharpness", "exposure", "resolution", "contrast", "noise", "tech_score")
_DETAIL_KEYS = (
    "laplacian_var", "mean_luma", "over_ratio", "under_ratio",
    "width", "height", "pixels", "scale",
    "noise_sigma", "noise_sigma_raw", "sharpness_noise_factor",
)


def _record(img, width=None, height=None):
    """构造与图片尺寸一致的 ImageRecord（分析函数只读 width/height）。"""
    return ImageRecord(
        path="<memory>",
        width=img.width if width is None else width,
        height=img.height if height is None else height,
        fmt="PNG",
    )


def _analyze(img):
    return quality.analyze(_record(img), img, _CFG)


def test_scores_in_range_and_detail_fields():
    """所有子分都在 0-100，detail 字段齐全且尺寸信息正确。"""
    checker = fx.make_checker(512, cell=8)
    images = [
        checker,
        fx.make_blurred(checker, radius=8.0),
        fx.make_gradient(512),
        fx.make_solid(512, (255, 255, 255)),
        fx.make_dark(512),
        fx.make_flat(512),
        fx.make_noisy(512),
        fx.make_scene(512),
    ]
    for img in images:
        res = _analyze(img)
        for key in _SCORE_KEYS:
            assert key in res, f"缺少字段 {key}"
            value = res[key]
            assert isinstance(value, float), f"{key} 不是 float: {type(value)}"
            assert 0.0 <= value <= 100.0, f"{key} 越界: {value}"
        detail = res["detail"]
        for key in _DETAIL_KEYS:
            assert key in detail, f"detail 缺少字段 {key}"
        assert detail["width"] == img.width
        assert detail["height"] == img.height
        assert detail["pixels"] == img.width * img.height
        assert 0.0 <= detail["over_ratio"] <= 1.0
        assert 0.0 <= detail["under_ratio"] <= 1.0
        assert detail["laplacian_var"] >= 0.0
        assert detail["scale"] == 512  # 512x512 fixture 短边正好 512


def test_sharpness_checker_beats_blurred():
    """清晰棋盘的 sharpness 必须比高斯模糊版高 20 分以上。"""
    checker = fx.make_checker(512, cell=8)
    blurred = fx.make_blurred(checker, radius=8.0)
    sharp_score = _analyze(checker)["sharpness"]
    blur_score = _analyze(blurred)["sharpness"]
    assert sharp_score - blur_score > 20.0, (
        f"清晰图 {sharp_score:.1f} 与模糊图 {blur_score:.1f} 差距不足 20"
    )
    assert sharp_score > 70.0
    assert blur_score < 50.0


def test_sharpness_comparable_across_resolutions():
    """同一棋盘 512 与 1024 分辨率下的 sharpness 应接近（短边 512 归一化生效）。"""
    small = fx.make_checker(512, cell=8)
    big = fx.make_checker(1024, cell=8)
    s_small = _analyze(small)
    s_big = _analyze(big)
    assert s_small["sharpness"] > 70.0
    assert s_big["sharpness"] > 70.0
    assert abs(s_small["sharpness"] - s_big["sharpness"]) < 25.0, (
        f"跨分辨率差异过大: {s_small['sharpness']:.1f} vs {s_big['sharpness']:.1f}"
    )
    # 分辨率分仍按原始像素数区分
    assert s_big["detail"]["pixels"] > s_small["detail"]["pixels"]
    assert s_big["resolution"] > s_small["resolution"] + 30.0


def test_exposure_overexposed_and_dark_are_low():
    """纯白/过曝图曝光分明显低于正常场景；make_dark 同样偏低。"""
    scene = fx.make_scene(512)
    normal = _analyze(scene)["exposure"]
    white = _analyze(fx.make_solid(512, (255, 255, 255)))
    overexposed = _analyze(fx.make_overexposed(512))
    dark = _analyze(fx.make_dark(512))

    assert normal > 85.0, f"正常场景曝光分过低: {normal:.1f}"
    assert white["exposure"] < normal - 30.0, (
        f"纯白图 {white['exposure']:.1f} 未明显低于正常场景 {normal:.1f}"
    )
    assert overexposed["exposure"] < normal - 30.0
    assert dark["exposure"] < normal - 15.0, (
        f"深色图 {dark['exposure']:.1f} 未低于正常场景 {normal:.1f}"
    )
    # 过曝/欠曝占比来自 detail 原始指标
    assert white["detail"]["over_ratio"] > 0.95
    assert overexposed["detail"]["over_ratio"] > 0.95
    assert dark["detail"]["mean_luma"] < 20.0


def test_night_scene_not_penalized_as_underexposed():
    """夜景/低调：整体暗但有亮部（灯光/主光）不该按欠曝重罚；无亮部的纯欠曝仍然低。"""
    import numpy as np
    from PIL import Image, ImageDraw

    W, H = 900, 600
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dark = (
        np.stack(
            [18 + 8 * np.sin(xx * 0.01), 20 + 6 * np.sin(yy * 0.008), 30 + 5 * np.sin(xx * 0.013)],
            axis=2,
        )
        + rng.normal(0, 6, (H, W, 1))
    )
    night = Image.fromarray(np.clip(dark, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(night)
    for _ in range(25):
        x0 = int(rng.integers(0, W - 24))
        y0 = int(rng.integers(150, H - 24))
        draw.ellipse([x0, y0, x0 + 18, y0 + 18], fill=(255, 230, 160))

    res = _analyze(night)
    assert res["detail"]["mean_luma"] < 60.0
    assert res["detail"]["bright_level"] > 150.0
    assert res["exposure"] > 75.0, f"夜景曝光分只有 {res['exposure']:.1f}"

    under = Image.fromarray(np.clip(dark * 0.3, 0, 255).astype(np.uint8))
    res2 = _analyze(under)
    assert res2["detail"]["bright_level"] < 60.0
    assert res2["exposure"] < 60.0, f"纯欠曝曝光分居然有 {res2['exposure']:.1f}"


def test_noise_cleanliness_direction():
    """高噪点图干净度应明显低于正常场景图。"""
    scene = fx.make_scene(512)
    noisy = fx.make_noisy(512)
    clean_score = _analyze(scene)["noise"]
    noisy_score = _analyze(noisy)["noise"]
    assert clean_score - noisy_score > 20.0, (
        f"干净图 {clean_score:.1f} 与噪点图 {noisy_score:.1f} 差距不足"
    )
    assert clean_score > 80.0
    assert noisy_score < 60.0


def test_noise_does_not_inflate_sharpness():
    """像素级噪声会抬高 Laplacian 方差，但不能因此把噪点图算成「超清晰」。

    修前实测：给平滑场景加 sigma=20 的高斯噪声，sharpness 从 35 飙到 100、tech 反而更高。
    """
    import numpy as np
    from PIL import Image

    scene = fx.make_scene(512)
    gray = np.asarray(scene.convert("L"), dtype=np.float32)
    rng = np.random.default_rng(5)
    noisy_arr = gray[..., None] + rng.normal(0.0, 20.0, (512, 512, 3))
    noisy = Image.fromarray(np.clip(noisy_arr, 0, 255).astype(np.uint8))

    sharp_clean = _analyze(scene)["sharpness"]
    res_noisy = _analyze(noisy)
    assert res_noisy["sharpness"] < 70.0, (
        f"噪点图的清晰度 {res_noisy['sharpness']:.1f} 没被压下来（噪声被当成细节了）"
    )
    assert res_noisy["detail"]["sharpness_noise_factor"] < 0.8, "噪声打折因子没生效"
    assert res_noisy["sharpness"] <= sharp_clean + 10.0, "噪点图清晰度不该超过干净图太多"


def test_periodic_texture_not_treated_as_noise():
    """百叶窗/栅栏这类周期性细纹理是结构，不该被当成噪点扣分或压清晰度。

    修前实测：4px 周期条纹的 noise 只有 45 分、sharpness 被打到 40。
    """
    import numpy as np
    from PIL import Image

    arr = np.full((512, 512, 3), 120, dtype=np.uint8)
    arr[:, 0::4] = 190
    arr[:, 1::4] = 190
    tex = Image.fromarray(arr)

    res = _analyze(tex)
    assert res["noise"] > 80.0, f"周期纹理被当成噪点，noise={res['noise']:.1f}"
    assert res["detail"]["noise_sigma"] < res["detail"]["noise_sigma_raw"] * 0.6, (
        "结构校正没有把纹理残差从噪声里剔除"
    )
    assert res["sharpness"] > 80.0, f"周期纹理的清晰度被误压到 {res['sharpness']:.1f}"


def test_resolution_score_monotonic():
    """像素越多分辨率分越高，2MP 以上满分附近，极小图接近 0。"""
    tiny = fx.make_solid(64, (128, 128, 128))          # 0.004MP
    small = fx.make_solid(512, (128, 128, 128))        # 0.26MP
    large = fx.make_solid(1536, (128, 128, 128))       # 2.36MP
    r_tiny = _analyze(tiny)["resolution"]
    r_small = _analyze(small)["resolution"]
    r_large = _analyze(large)["resolution"]
    assert r_tiny < 10.0
    assert r_small < r_large
    assert r_large >= 99.0
    assert r_tiny < r_small < 60.0


def test_analyze_path_from_disk():
    """analyze_path 走 util.load_image 解码，尺寸/分数与直接 analyze 一致。"""
    tmp = fx.temp_dir()
    try:
        path = fx.write(fx.make_checker(512, cell=8), os.path.join(tmp, "checker.png"))
        res = quality.analyze_path(path, _CFG)
        for key in _SCORE_KEYS:
            assert 0.0 <= res[key] <= 100.0
        assert res["detail"]["width"] == 512
        assert res["detail"]["height"] == 512
        assert res["sharpness"] > 70.0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_tiny_image_does_not_crash():
    """极小图（1x1）不能抛异常，分数仍在 0-100。"""
    from PIL import Image

    img = Image.new("RGB", (1, 1), (128, 128, 128))
    res = quality.analyze(_record(img), img, _CFG)
    for key in _SCORE_KEYS:
        assert 0.0 <= res[key] <= 100.0


def test_quality_performance_budget():
    """性能护栏：1024 长边图单次分析应远低于预算（防回归，门槛放宽防抖动）。"""
    img = fx.make_scene(seed=3, size=1024, subject_pos=(0.35, 0.4))
    rec = _record(img)
    quality.analyze(rec, img, _CFG)  # 预热（首次调用有缓存/导入开销）
    runs = 5
    t0 = time.perf_counter()
    for _ in range(runs):
        quality.analyze(rec, img, _CFG)
    per_call_ms = (time.perf_counter() - t0) / runs * 1000.0
    assert per_call_ms < 250.0, f"单图 quality 耗时 {per_call_ms:.1f}ms，超出护栏"
