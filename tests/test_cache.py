# -*- coding: utf-8 -*-
"""cache.py 的测试：命中、失效、禁用、裁剪。"""
from __future__ import annotations

from autopick.cache import AnalysisCache
from autopick.config import Config
from autopick.models import ImageRecord


def _rec(path="a.jpg", mtime=1000.0, size=12345) -> ImageRecord:
    return ImageRecord(path=path, name=path, size=size, mtime=mtime)


def _cache(tmpdir: str, enabled: bool = True) -> AnalysisCache:
    return AnalysisCache(tmpdir, enabled=enabled).load()


def test_cache_put_get_roundtrip():
    import fixtures

    d = fixtures.temp_dir("autopick_cache_")
    cfg = Config()
    rec = _rec()
    c = _cache(d)
    assert c.get(rec, cfg) is None

    payload = {"meta": {"width": 64, "height": 64}, "tech": {"tech_score": 80.0}}
    c.put(rec, cfg, payload)
    c.save()

    c2 = _cache(d)
    got = c2.get(rec, cfg)
    assert got is not None
    assert got["tech"]["tech_score"] == 80.0


def test_cache_invalidated_by_mtime():
    import fixtures

    d = fixtures.temp_dir("autopick_cache_mtime_")
    cfg = Config()
    rec = _rec(mtime=1000.0)
    c = _cache(d)
    c.put(rec, cfg, {"v": 1})
    c.save()

    rec2 = _rec(mtime=2000.0)
    assert _cache(d).get(rec2, cfg) is None


def test_cache_invalidated_by_config():
    import fixtures

    d = fixtures.temp_dir("autopick_cache_cfg_")
    cfg = Config()
    cfg.analyze_max_side = 1024
    rec = _rec()
    c = _cache(d)
    c.put(rec, cfg, {"v": 1})
    c.save()

    cfg2 = Config()
    cfg2.analyze_max_side = 512
    assert _cache(d).get(rec, cfg2) is None


def test_cache_disabled():
    import fixtures

    d = fixtures.temp_dir("autopick_cache_off_")
    cfg = Config()
    rec = _rec()
    c = _cache(d, enabled=False)
    assert c.get(rec, cfg) is None
    c.put(rec, cfg, {"v": 1})
    assert c.get(rec, cfg) is None


def test_cache_prune():
    import fixtures

    d = fixtures.temp_dir("autopick_cache_prune_")
    cfg = Config()
    rec1, rec2 = _rec("a.jpg"), _rec("b.jpg")
    c = _cache(d)
    c.put(rec1, cfg, {"v": 1})
    c.put(rec2, cfg, {"v": 2})
    keep = {c.key(rec1, cfg)}
    c.prune(keep)
    assert c.get(rec1, cfg) is not None
    assert c.get(rec2, cfg) is None
