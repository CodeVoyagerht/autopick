# -*- coding: utf-8 -*-
"""scoring.py 的测试：加权、权重归一化、等级、筛选规则、统计。"""
from __future__ import annotations

from autopick import scoring
from autopick.config import Config
from autopick.models import ImageRecord


def _rec(path: str, tech=None, aes=None, ai=None) -> ImageRecord:
    r = ImageRecord(path=path, name=path, size=1, mtime=0.0)
    if tech is not None:
        r.tech = {"tech_score": tech}
    if aes is not None:
        r.aesthetic = {"aesthetic_score": aes}
    if ai is not None:
        r.ai = ai
    return r


def test_weighted_score_offline():
    cfg = Config()
    r = _rec("a.jpg", tech=90.0, aes=80.0)
    scoring.score_record(r, cfg)
    # (90*0.35 + 80*0.25) / 0.60 = 85.833...
    assert set(r.scores) == {"tech", "aesthetic"}
    assert abs(r.final_score - 85.83) < 0.05, r.final_score
    assert r.grade == "A"


def test_weight_renormalized_with_ai():
    """加入 AI 维度后，权重总和仍归一化到 100，同分数应得到同一总分。"""
    cfg = Config()
    r1 = _rec("a.jpg", tech=80.0, aes=80.0)
    r2 = _rec("b.jpg", tech=80.0, aes=80.0, ai={"ok": True, "content_score": 80.0, "semantic_score": 80.0})
    scoring.score_record(r1, cfg)
    scoring.score_record(r2, cfg)
    assert abs(r1.final_score - 80.0) < 0.01
    assert abs(r2.final_score - 80.0) < 0.01


def test_ai_failed_result_ignored():
    cfg = Config()
    r = _rec("a.jpg", tech=70.0, aes=70.0, ai={"ok": False, "error": "timeout"})
    scoring.score_record(r, cfg)
    assert set(r.scores) == {"tech", "aesthetic"}
    assert abs(r.final_score - 70.0) < 0.01


def test_custom_weights():
    cfg = Config()
    cfg.weights = {"tech": 1.0, "aesthetic": 0.0, "content": 0.0, "semantic": 0.0}
    r = _rec("a.jpg", tech=40.0, aes=100.0)
    scoring.score_record(r, cfg)
    assert abs(r.final_score - 40.0) < 0.01


def test_grade_thresholds():
    assert scoring.grade_of(100) == "S"
    assert scoring.grade_of(88) == "S"
    assert scoring.grade_of(87.9) == "A"
    assert scoring.grade_of(78) == "A"
    assert scoring.grade_of(68) == "B"
    assert scoring.grade_of(58) == "C"
    assert scoring.grade_of(0) == "D"


def test_apply_selection_min_score_and_top():
    cfg = Config()
    cfg.min_score = 60.0
    cfg.top = 2
    recs = [
        _rec("a.jpg", tech=95.0, aes=95.0),
        _rec("b.jpg", tech=90.0, aes=90.0),
        _rec("c.jpg", tech=85.0, aes=85.0),
        _rec("d.jpg", tech=20.0, aes=20.0),
        _rec("e.jpg", tech=10.0, aes=10.0),
    ]
    for r in recs:
        scoring.score_record(r, cfg)
    scoring.apply_selection(recs, cfg)
    selected = [r for r in recs if r.verdict == "selected"]
    rejected = [r for r in recs if r.verdict == "rejected"]
    assert len(selected) == 2, [r.path for r in selected]
    assert len(rejected) == 3
    assert selected[0].path == "a.jpg"
    assert selected[1].path == "b.jpg"
    assert [r.rank for r in selected] == [1, 2]
    assert all(
        any("超出 top" in x or "低于门槛" in x for x in r.reasons) for r in rejected
    )


def test_apply_selection_duplicates_not_selected():
    cfg = Config()
    cfg.min_score = 0.0
    recs = [_rec("a.jpg", tech=90.0, aes=90.0), _rec("b.jpg", tech=90.0, aes=90.0)]
    for r in recs:
        scoring.score_record(r, cfg)
    recs[1].verdict = "duplicate"
    scoring.apply_selection(recs, cfg)
    assert recs[0].verdict == "selected"
    assert recs[1].verdict == "duplicate"
    assert recs[0].rank == 1


def test_apply_selection_error_stays_error():
    cfg = Config()
    recs = [_rec("ok.jpg", tech=90.0, aes=90.0)]
    bad = _rec("bad.jpg")
    bad.error = "decode failed"
    bad.verdict = "error"
    recs.append(bad)
    for r in recs:
        scoring.score_record(r, cfg)
    scoring.apply_selection(recs, cfg)
    assert bad.verdict == "error"
    assert recs[0].verdict == "selected"


def test_enforce_min_score_false_selects_all():
    cfg = Config()
    cfg.min_score = 99.0
    cfg.enforce_min_score = False
    recs = [_rec("a.jpg", tech=10.0, aes=10.0), _rec("b.jpg", tech=20.0, aes=20.0)]
    for r in recs:
        scoring.score_record(r, cfg)
    scoring.apply_selection(recs, cfg)
    assert all(r.verdict == "selected" for r in recs)


def test_summarize_counts():
    cfg = Config()
    recs = [_rec("a.jpg", tech=90.0, aes=90.0), _rec("b.jpg", tech=50.0, aes=50.0)]
    for r in recs:
        scoring.score_record(r, cfg)
    recs[1].verdict = "duplicate"
    s = scoring.summarize(recs)
    assert s["total"] == 2
    assert s["duplicate"] == 1
    assert s["grade_S"] + s["grade_A"] + s["grade_B"] + s["grade_C"] + s["grade_D"] == 2
