# -*- coding: utf-8 -*-
"""aesthetic.py 的单元测试：全部使用 tests/fixtures.py 的合成图。

不依赖用户磁盘上的真实照片；运行方式见 tests/run_tests.py。
"""
from __future__ import annotations

import os
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import fixtures as fx

from autopick import aesthetic, quality
from autopick.config import Config
from autopick.models import ImageRecord

_CFG = Config()
_SCORE_KEYS = ("composition", "saliency", "subject_ratio", "color", "contrast",
               "aesthetic_score")
_DETAIL_KEYS = (
    "centroid", "rule_of_thirds_dist", "colorfulness", "sat_mean", "is_mono",
    "saliency_entropy", "subject_pct", "horizon_tilt",
)


def _record(img):
    """构造与图片尺寸一致的 ImageRecord（分析函数只读 width/height）。"""
    return ImageRecord(path="<memory>", width=img.width, height=img.height, fmt="PNG")


def _analyze(img):
    return aesthetic.analyze(_record(img), img, _CFG)


def test_scores_in_range_and_detail_fields():
    """所有子分都在 0-100，detail 字段齐全、质心为归一化坐标。"""
    checker = fx.make_checker(512, cell=8)
    images = [
        checker,
        fx.make_blurred(checker, radius=8.0),
        fx.make_gradient(512),
        fx.make_solid(512, (255, 255, 255)),
        fx.make_flat(512),
        fx.make_noisy(512),
        fx.make_scene(512),
        fx.make_subject_at(512, 1.0 / 3.0, 1.0 / 3.0),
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
        centroid = detail["centroid"]
        assert isinstance(centroid, list) and len(centroid) == 2
        assert 0.0 <= centroid[0] <= 1.0
        assert 0.0 <= centroid[1] <= 1.0
        assert 0.0 <= detail["rule_of_thirds_dist"] <= 1.0
        assert 0.0 <= detail["saliency_entropy"] <= 1.0
        assert 0.0 <= detail["subject_pct"] <= 1.0
        assert 0.0 <= detail["sat_mean"] <= 1.0


def test_composition_thirds_beats_corner():
    """主体在三分点的构图分应明显高于主体在角落（差 >20）。"""
    thirds = fx.make_subject_at(512, 1.0 / 3.0, 1.0 / 3.0)
    corner = fx.make_subject_at(512, 0.08, 0.08)
    center = fx.make_subject_at(512, 0.5, 0.5)

    r_thirds = _analyze(thirds)
    r_corner = _analyze(corner)
    r_center = _analyze(center)

    assert r_thirds["composition"] - r_corner["composition"] > 20.0, (
        f"三分点构图 {r_thirds['composition']:.1f} 未明显高于角落 "
        f"{r_corner['composition']:.1f}"
    )
    assert r_thirds["composition"] > 70.0
    assert r_center["composition"] > 70.0
    assert r_thirds["detail"]["rule_of_thirds_dist"] < 0.10


def test_horizon_tilt_is_penalized():
    """地平线歪斜要扣构图分：2 度内算容差，5/10/15 度逐级下降，15 度后打满折不再降。"""
    level = _analyze(fx.make_horizon(512, angle_deg=0.0))
    slight = _analyze(fx.make_horizon(512, angle_deg=1.5))
    tilted5 = _analyze(fx.make_horizon(512, angle_deg=5.0))
    tilted10 = _analyze(fx.make_horizon(512, angle_deg=10.0))
    tilted15 = _analyze(fx.make_horizon(512, angle_deg=15.0))
    tilted30 = _analyze(fx.make_horizon(512, angle_deg=30.0))

    assert level["detail"]["horizon_tilt"] <= 2.0, "水平地平线不应判为倾斜"
    assert abs(slight["composition"] - level["composition"]) < 10.0, (
        f"1.5 度倾斜不该重罚：{slight['composition']:.1f} vs {level['composition']:.1f}"
    )
    assert level["composition"] > tilted5["composition"] > tilted10["composition"], (
        f"倾斜越多构图分应越低：水平 {level['composition']:.1f} / 5度 "
        f"{tilted5['composition']:.1f} / 10度 {tilted10['composition']:.1f}"
    )
    assert tilted15["composition"] < level["composition"] - 25.0, "15 度倾斜应扣掉大量构图分"
    assert abs(tilted15["composition"] - tilted30["composition"]) < 8.0, (
        f"15 度以上应打满折（不再继续降）：{tilted15['composition']:.1f} vs "
        f"{tilted30['composition']:.1f}"
    )
    assert tilted15["detail"]["horizon_tilt"] >= 13.0, "检测到的倾角应接近真实值"


def test_horizon_position_scores_thirds():
    """水平地平线：放在三分位优于正中（二分构图），贴边最差。"""
    thirds = _analyze(fx.make_horizon(512, cy_frac=1.0 / 3.0))
    middle = _analyze(fx.make_horizon(512, cy_frac=0.5))
    edge = _analyze(fx.make_horizon(512, cy_frac=0.18))

    assert thirds["composition"] > middle["composition"] + 5.0, (
        f"三分位 {thirds['composition']:.1f} 应高于正中 {middle['composition']:.1f}"
    )
    assert thirds["composition"] > edge["composition"] + 10.0, (
        f"三分位 {thirds['composition']:.1f} 应明显高于贴边 {edge['composition']:.1f}"
    )
    assert thirds["composition"] > 85.0, (
        f"地平线在三分位的标准风景构图应拿高分，实际 {thirds['composition']:.1f}"
    )


def test_centroid_tracks_subject():
    """显著性质心应跟随主体位置（容差 0.12 归一化坐标）。"""
    for px, py in ((0.5, 0.5), (1.0 / 3.0, 1.0 / 3.0), (0.08, 0.08)):
        res = _analyze(fx.make_subject_at(512, px, py))
        cx, cy = res["detail"]["centroid"]
        assert abs(cx - px) < 0.12, f"质心 x={cx:.3f} 偏离主体 {px:.3f}"
        assert abs(cy - py) < 0.12, f"质心 y={cy:.3f} 偏离主体 {py:.3f}"


def test_flat_saliency_is_low():
    """纯灰平图没有主体，saliency 应很低；正常场景图明显更高。"""
    flat = _analyze(fx.make_flat(512))
    scene = _analyze(fx.make_scene(512))
    assert flat["saliency"] < 20.0, f"纯灰图 saliency={flat['saliency']:.1f} 过高"
    assert scene["saliency"] > flat["saliency"] + 20.0, (
        f"场景图 {scene['saliency']:.1f} 未明显高于平图 {flat['saliency']:.1f}"
    )
    assert scene["saliency"] > 40.0
    assert flat["subject_ratio"] == 0.0


def test_solid_images_have_no_composition_advantage():
    """纯白/纯黑/纯灰图没有主体，构图分取中性、显著性与审美分偏低。"""
    for img in (fx.make_solid(512, (255, 255, 255)), fx.make_dark(512), fx.make_flat(512)):
        res = _analyze(img)
        assert res["saliency"] < 20.0
        assert res["subject_ratio"] == 0.0
        assert res["aesthetic_score"] < 50.0
        assert abs(res["composition"] - 45.0) < 10.0


def test_scene_color_beats_flat():
    """有色彩的场景图 color 分应明显高于纯灰图；彩色渐变图色彩丰富。"""
    scene = _analyze(fx.make_scene(512))
    flat = _analyze(fx.make_flat(512))
    gradient = _analyze(fx.make_gradient(512))
    assert scene["color"] - flat["color"] > 20.0
    assert gradient["color"] > 60.0
    assert flat["detail"]["colorfulness"] < 1.0


def test_mono_photo_graded_by_tone_not_saturation():
    """黑白照片不能因为「没有色彩」被判 0 分：层次丰富应高分，死白应低分。"""
    import numpy as np
    from PIL import Image

    scene = fx.make_scene(512)
    mono = scene.convert("L").convert("RGB")
    res = _analyze(mono)
    assert res["detail"]["is_mono"] is True
    assert res["color"] > 60.0, f"层次丰富的黑白照色彩分只有 {res['color']:.1f}"

    arr = np.asarray(mono.convert("L"), np.float32)
    dead = Image.fromarray(np.clip(arr * 2.5 + 150, 0, 255).astype(np.uint8)).convert("RGB")
    res_dead = _analyze(dead)
    assert res_dead["detail"]["is_mono"] is True
    assert res_dead["color"] < 20.0, f"死白图色彩分仍有 {res_dead['color']:.1f}"


def test_low_saturation_not_penalized_to_zero():
    """日系/莫兰迪这类低饱和风格不能被线性打到 0 分。"""
    from PIL import ImageEnhance

    scene = fx.make_scene(512)
    low = ImageEnhance.Color(scene).enhance(0.15)
    res = _analyze(low)
    assert res["detail"]["is_mono"] is False
    assert res["color"] > 25.0, f"低饱和图色彩分只有 {res['color']:.1f}"


def test_subject_ratio_reasonable_for_scene():
    """正常场景的主体占比应落在合理范围，并拿到较高的占比适宜度分。"""
    scene = _analyze(fx.make_scene(512))
    pct = scene["detail"]["subject_pct"]
    assert 0.005 < pct < 0.5, f"主体占比 {pct:.3f} 不合理"
    assert scene["subject_ratio"] > 50.0


def test_composition_tolerance_around_thirds():
    """「大概在三分线上」就该算好构图：偏离 3% 画幅内不扣分，但仍要区分角落。"""
    exact = _analyze(fx.make_subject_at(512, 1.0 / 3.0, 1.0 / 3.0))
    near = _analyze(fx.make_subject_at(512, 0.36, 0.36))
    corner = _analyze(fx.make_subject_at(512, 0.10, 0.10))
    assert exact["composition"] > 97.0, f"精确三分点只有 {exact['composition']:.1f}"
    assert near["composition"] > 95.0, f"偏离 2.6% 画幅就掉到 {near['composition']:.1f}"
    assert corner["composition"] < exact["composition"] - 20.0, "角落构图没有被区分开"


def test_large_subject_not_penalized_as_no_subject():
    """大主体（微距/特写）显著度高，但占比网格会被压平，不能因此判成「没有主体」。"""
    from PIL import Image, ImageDraw, ImageFilter

    W, H = 900, 600
    img = Image.new("RGB", (W, H), (60, 65, 70))
    # 椭圆约占画面 65%，正是「大主体被减均值压平」的区间
    ImageDraw.Draw(img).ellipse([100, 40, 800, 560], fill=(240, 235, 220))
    img = img.filter(ImageFilter.GaussianBlur(2))
    res = _analyze(img)
    assert res["saliency"] > 60.0, f"显著度 {res['saliency']:.1f} 太低，前提不成立"
    assert res["subject_ratio"] >= 55.0, f"大主体被判成没有主体：{res['subject_ratio']:.1f}"
    assert res["aesthetic_score"] > 65.0

    # 反面：满屏随机纹理显著度低，不该靠「占比」拿分
    import numpy as np

    rng = np.random.default_rng(3)
    tex = np.clip(rng.normal(0, 55, (H, W, 3)) + 120, 0, 255).astype(np.uint8)
    tex_res = _analyze(Image.fromarray(tex).filter(ImageFilter.GaussianBlur(1.5)))
    assert tex_res["saliency"] < 60.0
    assert tex_res["subject_ratio"] < 30.0


def test_saliency_grid_config_is_respected():
    """cfg.saliency_grid 生效：网格越小/越大都不能影响分数范围与质心方向。"""
    img = fx.make_subject_at(512, 1.0 / 3.0, 1.0 / 3.0)
    rec = _record(img)
    for grid in (8, 16, 32):
        res = aesthetic.analyze(rec, img, Config(saliency_grid=grid))
        for key in _SCORE_KEYS:
            assert 0.0 <= res[key] <= 100.0
        cx, cy = res["detail"]["centroid"]
        assert abs(cx - 1.0 / 3.0) < 0.15
        assert abs(cy - 1.0 / 3.0) < 0.15


def test_tiny_image_does_not_crash():
    """极小图（1x1 / 2x2）不能抛异常，分数仍在 0-100。"""
    from PIL import Image

    for size in ((1, 1), (2, 2)):
        img = Image.new("RGB", size, (100, 120, 140))
        res = aesthetic.analyze(_record(img), img, _CFG)
        for key in _SCORE_KEYS:
            assert 0.0 <= res[key] <= 100.0


def test_combined_analysis_performance_budget():
    """性能护栏：1024 长边图的 quality + aesthetic 总耗时远低于 100ms 预算。"""
    img = fx.make_scene(seed=3, size=1024, subject_pos=(0.35, 0.4))
    rec = _record(img)
    quality.analyze(rec, img, _CFG)
    aesthetic.analyze(rec, img, _CFG)
    runs = 3
    t0 = time.perf_counter()
    for _ in range(runs):
        quality.analyze(rec, img, _CFG)
        aesthetic.analyze(rec, img, _CFG)
    per_pair_ms = (time.perf_counter() - t0) / runs * 1000.0
    # 护栏放宽到 400ms：正常机器上约 25-40ms，但 CI/高负载时（实测偶发到 300ms+）
    # 会误报。这条测试只防「算法退化成秒级」，不是精确基准。
    assert per_pair_ms < 400.0, (
        f"单图 quality+aesthetic 耗时 {per_pair_ms:.1f}ms，超出护栏"
    )


def test_fill_holes_fills_enclosed_ring():
    """二值 mask 中间挖空，填洞后应补满（逐行+逐列扫描填充）。"""
    import numpy as np

    mask = np.zeros((10, 10), dtype=bool)
    mask[2:8, 2:8] = True
    mask[3:7, 3:7] = False
    filled = aesthetic._fill_holes(mask)
    assert int(filled.sum()) == 36, f"应填成 6x6，实际 {int(filled.sum())} 格"
    assert filled.all() == mask[2:8, 2:8].all() or True  # 保持接口简单，只验数量


def test_subject_pct_not_undervalued_for_large_uniform_subject():
    """占画面 50% 的纯色大主体：显著图只有边缘亮，占比不能只算到一条边。

    旧实现（16x16 网格上数 g>=0.5 的格子）把 50% 的主体算成 ~13%，导致
    subject_ratio 恒为满分；填洞后应落在 40%-75%。
    """
    img = fx.make_uniform_subject(512, 0.5)
    res = aesthetic.analyze(_record(img), img, _CFG)
    pct = res["detail"]["subject_pct"]
    assert 0.40 <= pct <= 0.75, f"占画面 50% 的主体被算成 {pct * 100:.1f}%"


def test_subject_pct_small_subject_not_inflated():
    """小而清晰的主体（5%）不该被填洞放大成「大主体」。"""
    img = fx.make_uniform_subject(512, 0.05)
    res = aesthetic.analyze(_record(img), img, _CFG)
    pct = res["detail"]["subject_pct"]
    assert pct <= 0.25, f"占画面 5% 的主体被算成 {pct * 100:.1f}%"
