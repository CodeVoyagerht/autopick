# -*- coding: utf-8 -*-
"""scan.py 的测试：目录扫描、过滤、单文件、异常路径。"""
from __future__ import annotations

import os

import fixtures


def _mk_img(name: str, size: int = 64) -> str:
    from PIL import Image

    d = fixtures.temp_dir()
    p = os.path.join(d, name)
    Image.new("RGB", (size, size), (120, 90, 60)).save(p)
    return p


def test_scan_directory_basic():
    d = fixtures.temp_dir("autopick_scan_")
    fixtures.make_all(d)
    from autopick.config import Config
    from autopick.scan import scan_directory

    recs, skipped = scan_directory(d, Config())
    files = [f for f in os.listdir(d) if f.endswith(".png")]
    assert len(recs) == len(files), (len(recs), len(files))
    assert skipped == []
    for r in recs:
        assert r.path.startswith(os.path.abspath(d)) or os.path.isabs(r.path)
        assert r.name.endswith(".png")
        assert r.size > 0
        assert r.rel


def test_scan_include_filter():
    d = fixtures.temp_dir("autopick_scan_inc_")
    fixtures.make_all(d)
    from autopick.config import Config
    from autopick.scan import scan_directory

    base, _ = scan_directory(d, Config())

    # include 是「额外包含」而不是替换：写一个不存在的通配符
    # 不会把默认扩展名（jpg/png/...）里的图排除掉。
    cfg = Config()
    cfg.include = ["*.notexist"]
    recs, _ = scan_directory(d, cfg)
    assert len(recs) == len(base)

    # 额外包含非默认扩展名（例如相机的 .raw）时会真的多扫出来
    raw = os.path.join(d, "shot.raw")
    with open(raw, "wb") as f:
        f.write(b"\x00" * 16)
    cfg.include = ["*.raw"]
    recs2, _ = scan_directory(d, cfg)
    assert len(recs2) == len(base) + 1
    assert any(r.path == raw for r in recs2)


def test_scan_exclude_dir():
    d = fixtures.temp_dir("autopick_scan_exc_")
    fixtures.make_all(d)
    sub = os.path.join(d, "skipme")
    os.makedirs(sub)
    from PIL import Image

    Image.new("RGB", (32, 32), (10, 20, 30)).save(os.path.join(sub, "x.png"))

    from autopick.config import Config
    from autopick.scan import scan_directory

    cfg = Config()
    cfg.exclude = ["skipme"]
    recs, _ = scan_directory(d, cfg)
    assert all("skipme" not in r.path for r in recs)


def test_scan_no_recursive():
    d = fixtures.temp_dir("autopick_scan_rec_")
    os.makedirs(os.path.join(d, "sub"))
    from PIL import Image

    Image.new("RGB", (32, 32), (1, 2, 3)).save(os.path.join(d, "top.png"))
    Image.new("RGB", (32, 32), (4, 5, 6)).save(os.path.join(d, "sub", "deep.png"))

    from autopick.config import Config
    from autopick.scan import scan_directory

    cfg = Config()
    cfg.recursive = False
    recs, _ = scan_directory(d, cfg)
    assert len(recs) == 1
    assert recs[0].name == "top.png"


def test_scan_single_file():
    p = _mk_img("single.png")
    from autopick.config import Config
    from autopick.scan import scan_directory

    recs, _ = scan_directory(p, Config())
    assert len(recs) == 1
    assert recs[0].name == "single.png"


def test_load_image_handles_16bit_png():
    """16-bit 灰度 PNG 不能被 convert("RGB") 截断成纯白（曾导致 tech 24 分、phash 全 0）。"""
    import numpy as np
    from PIL import Image

    from autopick import util

    d = fixtures.temp_dir("autopick_16bit_")
    arr = (np.linspace(40, 210, 64 * 48).reshape(48, 64)).astype(np.uint16) * 257
    p = os.path.join(d, "16bit.png")
    Image.fromarray(arr).save(p)

    loaded = util.load_image(p, 256)
    px = np.asarray(loaded.image)
    assert loaded.width == 64 and loaded.height == 48
    assert 80.0 < float(px.mean()) < 200.0, f"16-bit 图被压成 {float(px.mean()):.0f}"
    assert float(px.std()) > 10.0, "16-bit 图没有层次，可能被截断成纯色"


def test_scan_missing_path_raises():
    from autopick.config import Config
    from autopick.scan import scan_directory

    try:
        scan_directory("Z:/definitely/not/exists/autopick", Config())
    except FileNotFoundError:
        return
    raise AssertionError("不存在路径应抛 FileNotFoundError")
