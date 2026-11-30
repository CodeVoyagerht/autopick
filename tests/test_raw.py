# -*- coding: utf-8 -*-
"""RAW 支持测试：内嵌预览提取、RAW+JPG 配对、独立 RAW 评分、--copy-raw。

用「垃圾头 + 真 JPEG + 垃圾尾」合成假 RAW —— 真实相机 RAW 的 TIFF/CR3 结构是
私有格式，但预览帧同样是标准 JPEG，程序只关心能不能从字节流里切出完整 JPEG。
"""
from __future__ import annotations

import io
import os
import shutil
from contextlib import contextmanager

from PIL import Image

from autopick import raw as raw_mod
from autopick.config import Config
from autopick.scan import scan_directory
from autopick.util import load_image

from fixtures import make_scene, make_gradient, write


@contextmanager
def _tempdir():
    import tempfile

    tmp = tempfile.mkdtemp(prefix="ap_rawtest_")
    try:
        yield tmp
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _jpeg_bytes(im: Image.Image, quality: int = 90) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _fake_raw(path: str, preview: Image.Image, pad: int = 3000) -> str:
    """写一个假 RAW：开头/结尾塞垃圾字节，中间放一张真 JPEG 预览。"""
    blob = b"\x00\x11\x22MOCKRAWHEADER" * (pad // 18) + _jpeg_bytes(preview) + b"\xff" * pad
    with open(path, "wb") as fh:
        fh.write(blob)
    return path


# --------------------------------------------------------------------------- #
# raw 模块
# --------------------------------------------------------------------------- #
def test_is_raw_and_label() -> None:
    """扩展名识别与标签。"""
    assert raw_mod.is_raw("a.CR3") and raw_mod.is_raw("b/x.NEF") and raw_mod.is_raw("c.dng")
    assert not raw_mod.is_raw("a.jpg") and not raw_mod.is_raw("noext")
    assert raw_mod.raw_label("IMG_1.CR3") == "CR3"
    assert raw_mod.raw_label("IMG_2.arw") == "ARW"
    assert raw_mod.raw_label("IMG_3.jpg") == ""


def test_extract_preview_from_synthetic_raw() -> None:
    """能从假 RAW 里切出内嵌 JPEG，尺寸正确。"""
    with _tempdir() as tmp:
        p = _fake_raw(os.path.join(tmp, "IMG_9001.CR3"), make_scene(size=600, seed=3))
        prev = raw_mod.extract_preview(p)
        assert prev is not None and len(prev) > 4096
        with Image.open(io.BytesIO(prev)) as im:
            assert im.size == (600, 600), f"预览尺寸不符：{im.size}"
            assert im.format == "JPEG"


def test_extract_preview_skips_tiny_thumbnail() -> None:
    """相机小缩略图（短边 < 480）要跳过，取大预览。"""
    with _tempdir() as tmp:
        small = _jpeg_bytes(make_gradient(size=160))
        big = _jpeg_bytes(make_scene(size=640, seed=5))
        p = os.path.join(tmp, "IMG_9002.NEF")
        with open(p, "wb") as fh:
            fh.write(b"HEAD" * 100 + small + b"MID" * 100 + big + b"TAIL" * 100)
        prev = raw_mod.extract_preview(p)
        assert prev is not None
        with Image.open(io.BytesIO(prev)) as im:
            assert im.size == (640, 640), f"应取最大预览而不是缩略图：{im.size}"


def test_extract_preview_returns_none_without_jpeg() -> None:
    """没有内嵌 JPEG 的假 RAW 返回 None。"""
    with _tempdir() as tmp:
        p = os.path.join(tmp, "IMG_9003.ARW")
        with open(p, "wb") as fh:
            fh.write(b"\x00\x01\x02" * 5000)
        assert raw_mod.extract_preview(p) is None


# --------------------------------------------------------------------------- #
# 扫描配对
# --------------------------------------------------------------------------- #
def test_raw_jpg_pairing() -> None:
    """同名 JPG + RAW 合并成一条记录，用 JPG 评分，RAW 路径挂到 raw_path。"""
    with _tempdir() as tmp:
        write(make_scene(size=500, seed=11), os.path.join(tmp, "IMG_1001.JPG"))
        _fake_raw(os.path.join(tmp, "IMG_1001.CR3"), make_scene(size=500, seed=11))
        write(make_scene(size=500, seed=12), os.path.join(tmp, "IMG_1002.JPG"))

        recs, _ = scan_directory(tmp, Config())
        assert len(recs) == 2, f"配对后应为 2 条，实际 {len(recs)}：{[r.name for r in recs]}"
        by_name = {r.name.upper(): r for r in recs}
        paired = by_name["IMG_1001.JPG"]
        assert paired.raw_path and paired.raw_path.upper().endswith(".CR3")
        assert by_name["IMG_1002.JPG"].raw_path is None


def test_raw_pairing_can_be_disabled() -> None:
    """cfg.raw_pair=False 时 RAW 与 JPG 分开各算一张。"""
    with _tempdir() as tmp:
        write(make_scene(size=400, seed=21), os.path.join(tmp, "IMG_2001.JPG"))
        _fake_raw(os.path.join(tmp, "IMG_2001.CR3"), make_scene(size=400, seed=21))
        cfg = Config()
        cfg.raw_pair = False
        recs, _ = scan_directory(tmp, cfg)
        assert len(recs) == 2, f"关闭配对后应为 2 条，实际 {len(recs)}"


def test_standalone_raw_uses_preview() -> None:
    """没有同名 JPG 的 RAW 单独成记录，并用自己的内嵌预览评分。"""
    from autopick.cli import analyze_one

    with _tempdir() as tmp:
        p = _fake_raw(os.path.join(tmp, "IMG_3001.ARW"), make_scene(size=700, seed=31))
        recs, _ = scan_directory(tmp, Config())
        assert len(recs) == 1
        rec = recs[0]

        res = analyze_one(rec.path, Config())
        assert res["error"] is None, f"独立 RAW 不应报错：{res['error']}"
        meta = res["meta"]
        assert meta["width"] == 700 and meta["height"] == 700, \
            f"尺寸应来自预览：{meta['width']}x{meta['height']}"
        assert res["tech"]["tech_score"] > 0, "RAW 预览应能算出技术分"

        loaded = load_image(rec.path, 1024)
        assert loaded.fmt == "RAW:ARW", f"fmt 应为 RAW:ARW，实际 {loaded.fmt!r}"
        assert loaded.width == 700 and loaded.height == 700


def test_raw_without_preview_reports_error() -> None:
    """RAW 里没有可用预览时，analyze 记录 error 而不是崩溃。"""
    from autopick.cli import analyze_one

    with _tempdir() as tmp:
        p = os.path.join(tmp, "IMG_4001.RAF")
        with open(p, "wb") as fh:
            fh.write(b"\x00" * 9000)
        cfg = Config()
        res = analyze_one(p, cfg)
        assert res["error"], "无预览的 RAW 应带 error"
        assert "预览" in str(res["error"]), f"错误文案应提示预览问题：{res['error']}"


# --------------------------------------------------------------------------- #
# 输出与统计
# --------------------------------------------------------------------------- #
def test_format_key_labels() -> None:
    """format_key 对 JPG / 独立 RAW / 配对 RAW 都给出可读标签。"""
    from autopick.models import ImageRecord
    from autopick.scoring import format_key

    jpg = ImageRecord(path="a.jpg", rel="a.jpg", name="a.jpg", fmt="JPEG")
    assert format_key(jpg) == "JPG"
    nef = ImageRecord(path="a.nef", rel="a.nef", name="a.nef", fmt="RAW:NEF")
    assert format_key(nef) == "NEF"
    paired = ImageRecord(path="a.jpg", rel="a.jpg", name="a.jpg", fmt="JPEG", raw_path="a.CR3")
    assert format_key(paired) == "JPG+CR3"


def test_summarize_reports_formats() -> None:
    """summarize 带格式分布；CSV 表头含 fmt 列。"""
    from autopick.models import ImageRecord
    from autopick.report import CSV_HEADER
    from autopick.scoring import summarize

    recs = [
        ImageRecord(path="a.jpg", rel="a.jpg", name="a.jpg", fmt="JPEG", verdict="selected"),
        ImageRecord(path="b.jpg", rel="b.jpg", name="b.jpg", fmt="JPEG", raw_path="b.CR3", verdict="selected"),
        ImageRecord(path="c.arw", rel="c.arw", name="c.arw", fmt="RAW:ARW", verdict="rejected"),
    ]
    summary = summarize(recs)
    assert summary["formats"] == {"JPG": 1, "JPG+CR3": 1, "ARW": 1}, summary["formats"]
    assert "fmt" in CSV_HEADER
    assert CSV_HEADER.index("fmt") == CSV_HEADER.index("pixels") + 1


def test_copy_raw_copies_paired_file() -> None:
    """--copy-raw 时精选图的配对 RAW 原件也落到 selected\\。"""
    from autopick.cli import _copy_selected
    from autopick.models import ImageRecord

    with _tempdir() as tmp:
        src = os.path.join(tmp, "src")
        os.makedirs(src, exist_ok=True)
        jpg = write(make_scene(size=300, seed=41), os.path.join(src, "IMG_5001.JPG"))
        rawp = _fake_raw(os.path.join(src, "IMG_5001.CR3"), make_scene(size=300, seed=41))
        out = os.path.join(tmp, "out")

        rec = ImageRecord(path=jpg, rel="IMG_5001.JPG", name="IMG_5001.JPG",
                          fmt="JPEG", raw_path=rawp, verdict="selected")
        cfg = Config()
        cfg.out = out
        cfg.copy_raw = True
        copied = _copy_selected([rec], cfg)
        assert copied == 1
        names = sorted(os.listdir(os.path.join(out, "selected")))
        assert "IMG_5001.JPG" in names and "IMG_5001.CR3" in names, names

        # 默认 copy_raw=False 时只出 JPG
        out2 = os.path.join(tmp, "out2")
        cfg2 = Config()
        cfg2.out = out2
        _copy_selected([rec], cfg2)
        names2 = sorted(os.listdir(os.path.join(out2, "selected")))
        assert names2 == ["IMG_5001.JPG"], names2


# --------------------------------------------------------------------------- #
# 格式筛选（--only-raw / --only-jpg）
# --------------------------------------------------------------------------- #
def test_only_fmt_filters_scan() -> None:
    """only_fmt='raw' 只留 RAW（不与 JPG 配对）；only_fmt='jpg' 只留 .jpg/.jpeg。"""
    with _tempdir() as tmp:
        write(make_scene(size=240, seed=51), os.path.join(tmp, "A_001.JPG"))
        _fake_raw(os.path.join(tmp, "A_001.CR3"), make_scene(size=240, seed=51))
        _fake_raw(os.path.join(tmp, "B_002.ARW"), make_scene(size=240, seed=52))
        write(make_scene(size=240, seed=53), os.path.join(tmp, "C_003.png"))
        write(make_scene(size=240, seed=54), os.path.join(tmp, "D_004.jpeg"))

        cfg_raw = Config()
        cfg_raw.only_fmt = "raw"
        recs_raw, _ = scan_directory(tmp, cfg_raw)
        assert sorted(r.name for r in recs_raw) == ["A_001.CR3", "B_002.ARW"], [r.name for r in recs_raw]
        assert all(r.raw_path is None for r in recs_raw), "只看 RAW 时不应再做配对"

        cfg_jpg = Config()
        cfg_jpg.only_fmt = "jpg"
        recs_jpg, _ = scan_directory(tmp, cfg_jpg)
        assert sorted(r.name for r in recs_jpg) == ["A_001.JPG", "D_004.jpeg"], [r.name for r in recs_jpg]

        # 默认（None）仍然是全部格式 + 配对
        recs_all, _ = scan_directory(tmp, Config())
        assert sorted(r.name for r in recs_all) == ["A_001.JPG", "B_002.ARW", "C_003.png", "D_004.jpeg"], [
            r.name for r in recs_all
        ]
        paired = [r for r in recs_all if r.raw_path]
        assert len(paired) == 1 and paired[0].name == "A_001.JPG", paired


def test_only_fmt_rejects_unknown_value() -> None:
    """配置文件里的 only_fmt 只允许 null / raw / jpg，坏值在扫描前报错。"""
    from autopick.config import _validate

    cfg = Config()
    cfg.only_fmt = "png"
    try:
        _validate(cfg)
    except ValueError as exc:
        assert "only_fmt" in str(exc), exc
    else:
        raise AssertionError("only_fmt='png' 应该被拒绝")

