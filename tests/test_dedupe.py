# -*- coding: utf-8 -*-
"""dedupe.py 的单元测试（全部用 fixtures 里的合成图 / 直接构造的 phash，不依赖真实照片）。

覆盖点（对应 docs/CONTRACT.md 四、测试要求）：
- dHash 定长、稳定、不同图距离大；
- 相似对汉明距离 <= 阈值且分到同组；不同图分到不同组；
- 长度 1 的组也返回；phash 为 None / error 的记录跳过；
- 尺寸比 < 0.5、时间窗硬条件、时间加分等合并规则；
- 16x16 灰度指纹二次校验：纯色/低细节图不再误判、真重复不误杀、缺指纹退回 hash；
- resolve_duplicates 组内只留 1 张非 duplicate，组 id / duplicate_of 正确；
- 1000 张规模走分桶而不是 O(n^2) 暴力（性能 + 分桶完整性冒烟测试）。
"""
from __future__ import annotations

import os
import sys
import time

# 允许以 `python tests/test_dedupe.py` 或 run_tests.py 两种方式运行
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_HERE, _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
from PIL import Image

import fixtures
from autopick import dedupe
from autopick.config import Config
from autopick.models import ImageRecord


# --------------------------------------------------------------------------- #
# 测试辅助
# --------------------------------------------------------------------------- #
def _record(
    path: str,
    phash: str | None,
    *,
    width: int = 512,
    height: int = 512,
    size: int = 1024,
    time_ts: float | None = None,
    final_score: float = 60.0,
    tech_score: float = 60.0,
    verdict: str = "candidate",
    error: str | None = None,
    fingerprint: list[float] | None = None,
) -> ImageRecord:
    """构造一条测试用 ImageRecord。"""
    rec = ImageRecord(
        path=path,
        rel=os.path.basename(path),
        name=os.path.basename(path),
        size=size,
        width=width,
        height=height,
        phash=phash,
        time_ts=time_ts,
        error=error,
        verdict=verdict,
        fingerprint=fingerprint,
    )
    rec.scores = {"tech": tech_score}
    rec.final_score = final_score
    return rec


def _fingerprint(img: "Image.Image") -> list[float]:
    """与 cli._fingerprint 保持一致：16x16 灰度指纹（BILINEAR，行优先，1 位小数）。"""
    small = img.convert("L").resize((16, 16), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.float32).ravel()
    return [round(float(v), 1) for v in arr]


def _rand_hash(rng: np.random.Generator) -> str:
    """构造 64 位随机指纹（16 个 hex 字符）。"""
    return f"{int(rng.integers(0, 1 << 63)) << 1:016x}"


def _groups_of(groups: list[list[ImageRecord]]) -> list[list[str]]:
    """把分组结果转成 path 列表，便于断言。"""
    return [[rec.path for rec in group] for group in groups]


# --------------------------------------------------------------------------- #
# compute_hash / hamming
# --------------------------------------------------------------------------- #
def test_compute_hash_is_stable_hex() -> None:
    """dHash 必须稳定、定长、可解析为十六进制。"""
    img = fixtures.make_checker(256, cell=8)
    h1 = dedupe.compute_hash(img)
    h2 = dedupe.compute_hash(img)
    assert h1 == h2, "同一张图两次哈希必须一致"
    assert isinstance(h1, str) and len(h1) == 16, f"默认 8x8 应输出 16 个 hex，实际 {h1!r}"
    int(h1, 16)  # 必须能按十六进制解析

    h4 = dedupe.compute_hash(img, size=4)
    assert len(h4) == 4, f"size=4 应输出 4 个 hex，实际 {h4!r}"


def test_compute_hash_rejects_bad_size() -> None:
    """非法 size 必须抛 ValueError。"""
    img = fixtures.make_checker(64)
    for bad in (0, -3):
        try:
            dedupe.compute_hash(img, size=bad)
        except ValueError:
            continue
        raise AssertionError(f"size={bad} 应抛 ValueError")


def test_hamming_basic() -> None:
    """汉明距离的基本性质。"""
    zero = "0" * 16
    full = "f" * 16
    assert dedupe.hamming(zero, zero) == 0
    assert dedupe.hamming(zero, full) == 64
    assert dedupe.hamming("00", "01") == 1
    # 长度不同按数值（左侧补 0）比较
    assert dedupe.hamming("f", "0f") == 0


def test_similar_pair_close_hash() -> None:
    """原图 + 轻微噪点：汉明距离必须在阈值内。"""
    cfg = Config()
    a, b = fixtures.make_similar_pair(512, seed=5)
    ha, hb = dedupe.compute_hash(a, cfg.dhash_size), dedupe.compute_hash(b, cfg.dhash_size)
    dist = dedupe.hamming(ha, hb)
    assert dist <= cfg.hamming_threshold, (
        f"相似对汉明距离 {dist} 超过阈值 {cfg.hamming_threshold}"
    )


def test_different_pair_far_hash() -> None:
    """明显不同的两张图：汉明距离必须大于阈值。"""
    cfg = Config()
    a, b = fixtures.make_different_pair(512)
    ha, hb = dedupe.compute_hash(a, cfg.dhash_size), dedupe.compute_hash(b, cfg.dhash_size)
    dist = dedupe.hamming(ha, hb)
    assert dist > cfg.hamming_threshold, (
        f"不同图汉明距离 {dist} 不应 <= 阈值 {cfg.hamming_threshold}"
    )


# --------------------------------------------------------------------------- #
# group_records
# --------------------------------------------------------------------------- #
def test_similar_pair_grouped_together() -> None:
    """相似对必须落在同一组，且组内只有这两张。"""
    cfg = Config()
    a, b = fixtures.make_similar_pair(512, seed=5)
    ra = _record("D:/photos/sim_a.png", dedupe.compute_hash(a))
    rb = _record("D:/photos/sim_b.png", dedupe.compute_hash(b))

    groups = dedupe.group_records([ra, rb], cfg)
    assert len(groups) == 1, f"相似对应合成 1 组，实际 {_groups_of(groups)}"
    assert len(groups[0]) == 2
    assert set(r.path for r in groups[0]) == {ra.path, rb.path}


def test_different_pair_separate_groups() -> None:
    """不同图必须分组，且每组长度为 1（长度 1 也要返回）。"""
    cfg = Config()
    a, b = fixtures.make_different_pair(512)
    ra = _record("D:/photos/diff_a.png", dedupe.compute_hash(a))
    rb = _record("D:/photos/diff_b.png", dedupe.compute_hash(b))

    groups = dedupe.group_records([ra, rb], cfg)
    assert len(groups) == 2, f"不同图应分 2 组，实际 {_groups_of(groups)}"
    assert all(len(g) == 1 for g in groups), "不同图不应被合并"


def test_singletons_returned_and_not_marked() -> None:
    """互不相似的记录：每张一个组，resolve_duplicates 不标记任何重复。"""
    cfg = Config()
    rng = np.random.default_rng(1234)
    records = [_record(f"D:/photos/rand_{i}.png", _rand_hash(rng)) for i in range(8)]
    groups = dedupe.group_records(records, cfg)
    assert len(groups) == 8
    assert all(len(g) == 1 for g in groups)
    marked = dedupe.resolve_duplicates(records, groups)
    assert marked == 0
    assert all(r.verdict == "candidate" for r in records)
    assert all(r.group_id is None for r in records)


def test_phash_none_and_error_records_skipped() -> None:
    """phash 为 None 或已标 error 的记录不进入任何组。"""
    cfg = Config()
    good = _record("D:/photos/good.png", "0f0f0f0f0f0f0f0f")
    no_hash = _record("D:/photos/nohash.png", None)
    bad = _record("D:/photos/bad.png", "0f0f0f0f0f0f0f0f", error="解码失败")

    groups = dedupe.group_records([good, no_hash, bad], cfg)
    assert len(groups) == 1, f"只有 good 应成组，实际 {_groups_of(groups)}"
    assert groups[0][0] is good


def test_size_ratio_blocks_merge() -> None:
    """指纹完全相同但尺寸比 < 0.5（不同裁剪）时不合并。"""
    cfg = Config()
    h = "0f0f0f0f0f0f0f0f"
    big = _record("D:/photos/big.png", h, width=512, height=512)
    small = _record("D:/photos/small.png", h, width=100, height=100)
    groups = dedupe.group_records([big, small], cfg)
    assert len(groups) == 2, "尺寸比 < 0.5 不应合并"

    # 尺寸接近（比例 >= 0.5）时指纹相同应合并
    near = _record("D:/photos/near.png", h, width=400, height=400)
    groups2 = dedupe.group_records([big, near], cfg)
    assert len(groups2) == 1 and len(groups2[0]) == 2, "尺寸比例 >= 0.5 且指纹相同应合并"


def test_time_window_hard_condition() -> None:
    """dedupe_require_time=True 时，双方都有时间但超出窗口 => 不合并。"""
    cfg = Config()
    h = "abcdef0123456789"
    r1 = _record("D:/photos/t1.png", h, time_ts=100.0)
    r2 = _record("D:/photos/t2.png", h, time_ts=100.0 + cfg.dedupe_time_window + 60.0)
    groups = dedupe.group_records([r1, r2], cfg)
    assert len(groups) == 1 and len(groups[0]) == 2, (
        "默认 require_time=False 时时间差只是加分项，超窗仍可合并"
    )

    cfg_hard = Config()
    cfg_hard.dedupe_require_time = True
    groups_hard = dedupe.group_records([r1, r2], cfg_hard)
    assert len(groups_hard) == 2, "require_time=True 时超窗不能合并"

    # 窗口内则允许合并
    r3 = _record("D:/photos/t3.png", h, time_ts=100.0 + cfg.dedupe_time_window / 2.0)
    groups_near = dedupe.group_records([r1, r3], cfg_hard)
    assert len(groups_near) == 1 and len(groups_near[0]) == 2, "时间窗内且指纹相同应合并"


def test_time_bonus_extends_threshold() -> None:
    """双方拍摄时间在窗口内时，允许的距离可放宽 _TIME_BONUS_BITS 位。"""
    cfg = Config()
    threshold = cfg.hamming_threshold
    bits = threshold + dedupe._TIME_BONUS_BITS  # 距离恰好超出基础阈值
    h1 = "0" * 16
    h2 = format((1 << bits) - 1, "016x")
    assert dedupe.hamming(h1, h2) == bits > threshold

    # 时间都缺失：不加分，超阈值 => 不合并
    a = _record("D:/photos/b1.png", h1)
    b = _record("D:/photos/b2.png", h2)
    assert len(dedupe.group_records([a, b], cfg)) == 2

    # 双方时间都落在窗口内：加分后允许合并
    a.time_ts = 1000.0
    b.time_ts = 1000.0 + cfg.dedupe_time_window / 2.0
    groups = dedupe.group_records([a, b], cfg)
    assert len(groups) == 1 and len(groups[0]) == 2, "时间窗内应获得阈值放宽"


def test_group_records_empty_and_single() -> None:
    """空输入返回空列表；单条记录返回一个长度为 1 的组。"""
    cfg = Config()
    assert dedupe.group_records([], cfg) == []
    one = _record("D:/photos/one.png", "0000000000000000")
    groups = dedupe.group_records([one], cfg)
    assert len(groups) == 1 and groups[0][0] is one


# --------------------------------------------------------------------------- #
# resolve_duplicates
# --------------------------------------------------------------------------- #
def test_resolve_duplicates_keeps_only_best() -> None:
    """组内按 final_score 保留一张，其余标 duplicate；组 id / duplicate_of 正确。"""
    cfg = Config()
    h = "00ff00ff00ff00ff"
    best = _record("D:/photos/best.png", h, final_score=85.0)
    worse = _record("D:/photos/worse.png", h, final_score=70.0)
    groups = dedupe.group_records([worse, best], cfg)
    assert len(groups) == 1 and len(groups[0]) == 2

    marked = dedupe.resolve_duplicates([worse, best], groups)
    assert marked == 1, f"应标记 1 张重复，实际 {marked}"
    assert best.verdict == "candidate", "胜者 verdict 不应被改成 duplicate"
    assert worse.verdict == "duplicate"
    assert worse.duplicate_of == best.path
    assert best.group_id == "g1" and worse.group_id == "g1"
    assert worse.reasons, "被标记重复时应追加原因"


def test_resolve_duplicates_tie_break_tech_then_size() -> None:
    """平局：先比 tech_score，再比文件大小。"""
    h = "1234567890abcdef"
    a = _record("D:/photos/a.png", h, final_score=80.0, tech_score=60.0, size=100)
    b = _record("D:/photos/b.png", h, final_score=80.0, tech_score=75.0, size=100)
    c = _record("D:/photos/c.png", h, final_score=80.0, tech_score=75.0, size=999)
    groups = [[a, b, c]]

    marked = dedupe.resolve_duplicates([a, b, c], groups)
    assert marked == 2
    assert c.verdict == "candidate", "tech 相同后应比文件大小，c 最大应胜出"
    assert a.verdict == b.verdict == "duplicate"
    assert a.duplicate_of == c.path and b.duplicate_of == c.path


def test_resolve_duplicates_skips_error_records() -> None:
    """已标 error 的图不参与择优，也不会被标记 duplicate。"""
    h = "fedcba9876543210"
    ok = _record("D:/photos/ok.png", h, final_score=50.0)
    broken = _record(
        "D:/photos/broken.png", h, final_score=99.0, verdict="error", error="解码失败"
    )
    groups = [[ok, broken]]

    marked = dedupe.resolve_duplicates([ok, broken], groups)
    assert marked == 0
    assert broken.verdict == "error"
    assert broken.duplicate_of is None


def test_resolve_duplicates_group_ids_sequential() -> None:
    """多个重复组的组 id 依次为 g1 / g2 ..."""
    h1 = "0f0f0f0f0f0f0f0f"
    h2 = "f0f0f0f0f0f0f0f0"
    a1 = _record("D:/photos/a1.png", h1, final_score=90.0)
    a2 = _record("D:/photos/a2.png", h1, final_score=20.0)
    b1 = _record("D:/photos/b1.png", h2, final_score=80.0)
    b2 = _record("D:/photos/b2.png", h2, final_score=30.0)
    groups = [[a1, a2], [b1, b2]]
    marked = dedupe.resolve_duplicates([a1, a2, b1, b2], groups)
    assert marked == 2
    assert a1.group_id == "g1" and a2.group_id == "g1"
    assert b1.group_id == "g2" and b2.group_id == "g2"
    assert a2.duplicate_of == a1.path and b2.duplicate_of == b1.path


# --------------------------------------------------------------------------- #
# 16x16 灰度指纹二次校验（纯色 / 低细节图误判修复）
# --------------------------------------------------------------------------- #
def _fp_record(path: str, img: "Image.Image", **kwargs) -> ImageRecord:
    """由合成图构造「带 phash + fingerprint」的记录（模拟 cli 分析阶段的结果）。"""
    return _record(path, dedupe.compute_hash(img), fingerprint=_fingerprint(img), **kwargs)


def test_fingerprint_rejects_pure_color_and_scene_collisions() -> None:
    """带指纹二次校验后：纯色图之间、白图与场景图不再误判重复。"""
    cfg = Config()
    white = _fp_record("D:/photos/white.png", fixtures.make_solid(512, (255, 255, 255)))
    dark = _fp_record("D:/photos/dark.png", fixtures.make_dark(512))
    flat = _fp_record("D:/photos/flat.png", fixtures.make_flat(512))
    scene = _fp_record("D:/photos/scene_center.png", fixtures.make_subject_at(512, 0.5, 0.5))

    # 不带指纹时这些纯色图会被哈希判成一组（回归用例，说明二次校验的必要性）
    bare = [
        _record("D:/photos/white.png", white.phash),
        _record("D:/photos/dark.png", dark.phash),
        _record("D:/photos/flat.png", flat.phash),
    ]
    assert len(dedupe.group_records(bare, cfg)) == 1, (
        "无指纹时纯色图 dHash 全 0 会合并（已知退化，需指纹校验兜底）"
    )

    # 白 / 黑 / 纯灰：哈希相同，但指纹差异巨大 => 各自成组
    color_groups = dedupe.group_records([white, dark, flat], cfg)
    assert len(color_groups) == 3, f"纯色图不应互相判重：{_groups_of(color_groups)}"
    assert all(len(g) == 1 for g in color_groups)

    # 白图 vs 场景图：哈希距离 <= 阈值，但指纹 RMSE 很大 => 不合并
    assert dedupe.hamming(white.phash, scene.phash) <= cfg.hamming_threshold
    groups = dedupe.group_records([white, scene], cfg)
    assert len(groups) == 2, f"白图与场景图不应判重：{_groups_of(groups)}"


def test_fingerprint_keeps_true_duplicates() -> None:
    """指纹二次校验不能误杀真重复：相似对、模糊图都应继续合并。"""
    cfg = Config()
    sim_a, sim_b = fixtures.make_similar_pair(512, seed=5)
    ra = _fp_record("D:/photos/sim_a.png", sim_a, final_score=80.0)
    rb = _fp_record("D:/photos/sim_b.png", sim_b, final_score=70.0)
    groups = dedupe.group_records([ra, rb], cfg)
    assert len(groups) == 1 and len(groups[0]) == 2, "相似对应继续合并"

    checker = fixtures.make_checker(512, cell=8)
    blurred = fixtures.make_blurred(checker, 8.0)
    rc = _fp_record("D:/photos/checker.png", checker)
    rd = _fp_record("D:/photos/blurred.png", blurred)
    assert dedupe.hamming(rc.phash, rd.phash) <= cfg.hamming_threshold
    groups2 = dedupe.group_records([rc, rd], cfg)
    assert len(groups2) == 1 and len(groups2[0]) == 2, "模糊不改结构，应继续合并"


def test_fingerprint_missing_falls_back_to_hash() -> None:
    """任一缺 fingerprint（或长度非法）时退回纯 hash 判据。"""
    cfg = Config()
    h = "00ff00ff00ff00ff"
    with_fp = _record("D:/photos/with_fp.png", h, fingerprint=[100.0] * 256)
    no_fp = _record("D:/photos/no_fp.png", h, fingerprint=None)
    bad_len = _record("D:/photos/bad_len.png", h, fingerprint=[100.0] * 100)

    # 任意两张组成的对都应合并（不能因缺指纹就拒绝）
    for pair in ((with_fp, no_fp), (no_fp, bad_len), (with_fp, bad_len)):
        g = dedupe.group_records(list(pair), cfg)
        assert len(g) == 1 and len(g[0]) == 2, (
            f"{pair[0].rel} 与 {pair[1].rel} 缺/坏指纹时应退回 hash 判据并合并"
        )


def test_fingerprint_rmse_boundary() -> None:
    """直接构造指纹验证 RMSE 边界：差值 1 / 28 / 29 / 31 的行为。"""
    cfg = Config()
    h = "f0f0f0f0f0f0f0f0"

    def rec(name: str, values: list[float]) -> ImageRecord:
        return _record(f"D:/photos/{name}.png", h, fingerprint=values)

    base = rec("base", [100.0] * 256)
    near = rec("near", [101.0] * 256)   # RMSE=1  => 合并
    edge = rec("edge", [128.0] * 256)   # RMSE=28，恰在阈值上（> 才拒绝）=> 合并
    over = rec("over", [129.0] * 256)   # RMSE=29 > 28 => 不合并
    far = rec("far", [131.0] * 256)     # 差 31 分 => 不合并

    for ok_pair in ((base, near), (base, edge)):
        g = dedupe.group_records(list(ok_pair), cfg)
        assert len(g) == 1 and len(g[0]) == 2, (
            f"{ok_pair[0].rel} 与 {ok_pair[1].rel} 应合并"
        )

    for bad_pair in ((base, over), (base, far)):
        g = dedupe.group_records(list(bad_pair), cfg)
        assert len(g) == 2, f"{bad_pair[0].rel} 与 {bad_pair[1].rel} 不应合并"

    stats = dedupe._fingerprint_stats(base, far)
    assert stats is not None
    rmse, mean_diff = stats
    assert abs(rmse - 31.0) < 1e-6 and abs(mean_diff - 31.0) < 1e-6


def test_fingerprint_low_detail_collision_not_merged() -> None:
    """低细节不同图（白 vs 纯灰 vs 黑）：dHash 相同但指纹能区分。"""
    cfg = Config()
    white = _fp_record("D:/photos/w.png", fixtures.make_solid(512, (255, 255, 255)))
    gray = _fp_record("D:/photos/g.png", fixtures.make_solid(512, (128, 128, 128)))
    black = _fp_record("D:/photos/b.png", fixtures.make_solid(512, (10, 10, 10)))
    assert white.phash == gray.phash == black.phash, "纯色图 dHash 相同（退化场景）"
    groups = dedupe.group_records([white, gray, black], cfg)
    assert len(groups) == 3, f"纯色图不应互相判重：{_groups_of(groups)}"


def test_fingerprint_exposure_variants_merged() -> None:
    """同一张图提亮/压暗/加对比度/偏色后仍应判重复（z-score 结构判据）。

    这些变体的 16x16 灰度 RMSE 会远超 28，dHash 也可能翻转若干位
    （提亮 1.35 实测距离 11 > 阈值 8），但结构没变——属于同一张图的不同曝光。
    """
    cfg = Config()
    base = fixtures.make_scene(seed=11, size=512)
    arr = np.asarray(base, dtype=np.float32)

    def _variant(fn) -> "Image.Image":
        return Image.fromarray(np.clip(fn(arr), 0, 255).astype(np.uint8))

    bright = _variant(lambda a: a * 1.35)
    dark = _variant(lambda a: a * 0.70)
    contrast = _variant(lambda a: (a - 128.0) * 1.25 + 128.0)
    warm = _variant(lambda a: a + np.array([30.0, -8.0, -22.0], dtype=np.float32))

    recs = [
        _fp_record("D:/photos/base.png", base, final_score=80.0),
        _fp_record("D:/photos/bright.png", bright, final_score=76.0),
        _fp_record("D:/photos/dark.png", dark, final_score=72.0),
        _fp_record("D:/photos/contrast.png", contrast, final_score=68.0),
        _fp_record("D:/photos/warm.png", warm, final_score=64.0),
    ]
    groups = dedupe.group_records(recs, cfg)
    assert len(groups) == 1 and len(groups[0]) == 5, (
        f"曝光/对比度/白平衡变体应合并为一组：{_groups_of(groups)}"
    )
    # 直接验证「哈希超阈值但结构一致」的兜底路径：把距离人为抬到阈值之上，
    # 只要结构高度同构仍应判重复（亮度大幅变化时真实距离会到 11 位左右）。
    bright_rec = recs[1]
    assert dedupe._fingerprint_same_structure(recs[0], bright_rec)
    assert dedupe._pair_duplicate(
        recs[0], bright_rec, cfg.hamming_threshold + 3, cfg
    ) is True, "结构一致时，哈希略超阈值也要合并"
    # 结构不一致的图即使距离刚好超一点也不能靠兜底合并
    other = _fp_record(
        "D:/photos/other.png",
        fixtures.make_scene(seed=11, size=512, subject_pos=(0.15, 0.85), subject_r=0.28),
    )
    assert dedupe._pair_duplicate(recs[0], other, cfg.hamming_threshold + 3, cfg) is False


def test_fingerprint_different_textures_not_merged() -> None:
    """不同纹理/构图不能被合并。

    随机噪点图缩到 16x16 后均值都趋近 128、RMSE 很小，灰度指纹本身没有分辨力
    （此时退回纯 hash 判据是已知取舍），但它们的 dHash 不同，整批分组必须分开。
    """
    cfg = Config()
    noisy_a = fixtures.make_noisy(size=512, seed=11)
    noisy_b = fixtures.make_noisy(size=512, seed=22)
    reco_a = _fp_record("D:/photos/noisy_a.png", noisy_a)
    reco_b = _fp_record("D:/photos/noisy_b.png", noisy_b)

    scene_a = fixtures.make_scene(seed=11, size=512, subject_pos=(0.2, 0.2), subject_r=0.10)
    scene_b = fixtures.make_scene(seed=11, size=512, subject_pos=(0.8, 0.8), subject_r=0.25)
    recs = [
        reco_a,
        reco_b,
        _fp_record("D:/photos/scene_a.png", scene_a),
        _fp_record("D:/photos/scene_b.png", scene_b),
    ]
    groups = dedupe.group_records(recs, cfg)
    assert len(groups) == 4, f"不同内容的图不应合并：{_groups_of(groups)}"

    # 结构完全不同的两张图，即使汉明距离被人为压到阈值内，也不能靠指纹合并
    assert dedupe._fingerprint_duplicate(reco_a, _fp_record(
        "D:/photos/scene_c.png", scene_a
    )) is False


# --------------------------------------------------------------------------- #
# 规模 / 复杂度冒烟测试
# --------------------------------------------------------------------------- #
def test_group_records_1000_scale_uses_bucketing() -> None:
    """1000 张随机指纹：耗时远低于暴力两两比较，且结果正确（全为单例）。

    分桶法在随机指纹下候选对约几千个，而暴力需要 499500 次比较；
    这里用宽松的 10s 上限防止 CI 抖动，同时验证候选对数量远小于 n^2。
    """
    cfg = Config()
    rng = np.random.default_rng(2024)
    values = [_rand_hash(rng) for _ in range(1000)]
    records = [_record(f"D:/photos/scale_{i:04d}.png", h) for i, h in enumerate(values)]

    start = time.perf_counter()
    groups = dedupe.group_records(records, cfg)
    elapsed = time.perf_counter() - start

    assert len(groups) == 1000, f"随机指纹应几乎全为单例，实际 {len(groups)} 组"
    assert elapsed < 10.0, f"1000 张去重耗时 {elapsed:.2f}s，疑似退化为 O(n^2)"
    # 分桶候选对数量应显著小于暴力 499500（实测约 23%，即约 11.7 万）
    bits = [int(h, 16) for h in values]
    pairs = dedupe._candidate_pairs(
        bits, 64, cfg.hamming_threshold + dedupe._TIME_BONUS_BITS
    )
    brute = 1000 * 999 // 2
    assert len(pairs) < brute * 0.3, (
        f"候选对 {len(pairs)} 应显著小于暴力 {brute}（分桶未生效？）"
    )


def test_planted_near_duplicates_found_at_scale() -> None:
    """1000 张里植入 50 对「汉明距离恰好 8」的相似对，分桶必须全部找到并合并。"""
    cfg = Config()
    rng = np.random.default_rng(7)
    size = 1000
    pairs_planted = 50
    hashes = [
        int(rng.integers(0, 1 << 63)) << 1 for _ in range(size)
    ]
    # 用低 8 位翻转制造距离 = 8 的相似对（等于阈值）
    flip = 0xFF
    for i in range(pairs_planted):
        partner = size - 1 - i
        hashes[partner] = hashes[i] ^ flip
    hexes = [f"{v:016x}" for v in hashes]
    records = [_record(f"D:/photos/plant_{i:04d}.png", h) for i, h in enumerate(hexes)]

    start = time.perf_counter()
    groups = dedupe.group_records(records, cfg)
    elapsed = time.perf_counter() - start

    grouped = dedupe.resolve_duplicates(records, groups)
    assert grouped == pairs_planted, f"应归并 {pairs_planted} 张，实际 {grouped}"
    assert len(groups) == size - pairs_planted, f"组数应为 {size - pairs_planted}"
    assert elapsed < 10.0, f"1000 张去重耗时 {elapsed:.2f}s，疑似退化为 O(n^2)"


def test_star_clustering_does_not_chain_merge() -> None:
    """A~B、B~C 相似但 A 与 C 不相似时，不能把 A/B/C 串成一组（星型聚类）。

    纯并查集（传递闭包）会在这里把三张并成一组；实测真实批量数据里，几百张
    连拍会被串成两个 300+ 张的巨型组，只选中极少数几张——那是灾难性的漏图。
    """
    cfg = Config()
    a = 0
    b = a ^ 0b111111                   # 与 A 距离 6（<= 阈值 8）
    c = b ^ 0b111111_000000            # 与 B 距离 6，与 A 距离 12（> 阈值 8）
    recs = [
        _record("D:/photos/a.png", f"{a:016x}"),
        _record("D:/photos/b.png", f"{b:016x}"),
        _record("D:/photos/c.png", f"{c:016x}"),
    ]
    groups = dedupe.group_records(recs, cfg)
    assert len(groups) == 2, f"链式相似不应串成一组：{_groups_of(groups)}"
    assert sorted(len(g) for g in groups) == [1, 2], _groups_of(groups)


def test_dedupe_mode_conservative_vs_balanced() -> None:
    """三档去重严格程度：conservative 不并曝光变体，balanced/aggressive 并。"""
    base = fixtures.make_scene(seed=11, size=512)
    arr = np.asarray(base, dtype=np.float32)
    bright = Image.fromarray(np.clip(arr * 1.35, 0, 255).astype(np.uint8))

    def _n_groups(mode: str) -> int:
        cfg = Config()
        cfg.dedupe_mode = mode
        recs = [
            _fp_record("D:/photos/base.png", base, final_score=80.0),
            _fp_record("D:/photos/bright.png", bright, final_score=76.0),
        ]
        return len(dedupe.group_records(recs, cfg))

    assert _n_groups("conservative") == 2, "conservative 不应合并曝光变体"
    assert _n_groups("balanced") == 1, "balanced 应合并曝光变体"
    assert _n_groups("aggressive") == 1, "aggressive 应合并曝光变体"


def test_dedupe_mode_config_validation() -> None:
    """非法 dedupe_mode 在配置校验阶段被拒（扫描之前）。"""
    from autopick import config as config_mod

    cfg = Config()
    cfg.dedupe_mode = "bogus"
    try:
        config_mod._validate(cfg)
    except ValueError as exc:
        assert "dedupe_mode" in str(exc), exc
    else:
        raise AssertionError("非法 dedupe_mode 应被拒绝")


def _mk_rec(name: str, score: float, ratio: tuple[float, float] | None) -> "object":
    from autopick.models import ImageRecord

    rec = ImageRecord(path=name, name=name)
    rec.final_score = score
    rec.scores = {"tech": 80.0}
    rec.color_ratio = ratio
    return rec


def test_cast_outlier_penalty_flips_winner() -> None:
    """连拍组里白平衡跑偏的那张（分数略高）不该被选成最优。"""
    normal = (1.00, 1.00)
    members = [
        _mk_rec("a.jpg", 72.0, normal),
        _mk_rec("b.jpg", 72.0, normal),
        _mk_rec("c.jpg", 72.0, normal),
        _mk_rec("warm.jpg", 73.0, (1.25, 0.72)),  # 偏暖，色分被抬高
    ]
    penalties = dedupe._cast_outlier_penalties(members)
    assert 3 in penalties and penalties[3] > 0.0, penalties
    assert dedupe.resolve_duplicates(list(members), [list(members)]) == 3
    winner = [r for r in members if r.verdict != "duplicate"][0]
    assert winner.name == "a.jpg", f"应留下正常白平衡的，实际 {winner.name}"


def test_cast_outlier_needs_enough_members() -> None:
    """组内不足 3 张时不判断色偏（没有多数参照）。"""
    members = [_mk_rec("a.jpg", 70.0, (1.0, 1.0)), _mk_rec("warm.jpg", 71.0, (1.3, 0.7))]
    assert dedupe._cast_outlier_penalties(members) == {}


def test_cast_outlier_all_shifted_no_penalty() -> None:
    """整组都偏色（同一光源）时不惩罚——中位数本身也偏。"""
    shifted = (1.20, 0.80)
    members = [_mk_rec(f"{i}.jpg", 70.0 + i, shifted) for i in range(4)]
    assert dedupe._cast_outlier_penalties(members) == {}


def test_cast_outlier_penalty_is_capped() -> None:
    """极端离群扣分有上限，不会把一张图扣成负分。"""
    members = [
        _mk_rec("a.jpg", 70.0, (1.0, 1.0)),
        _mk_rec("b.jpg", 70.0, (1.0, 1.0)),
        _mk_rec("c.jpg", 70.0, (1.0, 1.0)),
        _mk_rec("bad.jpg", 70.0, (2.0, 0.4)),  # dev = 1.0
    ]
    penalties = dedupe._cast_outlier_penalties(members)
    assert 3 in penalties
    assert penalties[3] <= dedupe._CAST_OUTLIER_MAX + 1e-9, penalties


if __name__ == "__main__":  # 便于单独运行：python tests/test_dedupe.py
    _failed = 0
    for _name, _fn in sorted(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            try:
                _fn()
                print(f"PASS {_name}")
            except Exception as _exc:  # noqa: BLE001
                _failed += 1
                print(f"FAIL {_name}: {_exc}")
    sys.exit(0 if _failed == 0 else 1)
