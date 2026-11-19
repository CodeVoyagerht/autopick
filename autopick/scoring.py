# -*- coding: utf-8 -*-
"""综合评分与筛选：把各模块分数加权成 final_score，并决定最终 verdict。

权重来源 cfg.weights（缺省见 config.DEFAULT_WEIGHTS）；某个维度不可用（例如没配 AI）
时，权重按剩余可用维度**比例重分配**，保证不同批次的 final_score 在同一尺度上可比。
"""
from __future__ import annotations

from .config import Config, GRADE_THRESHOLDS
from .models import ImageRecord


def grade_of(score: float, thresholds: list[tuple[str, float]] | None = None) -> str:
    """按分数返回 S/A/B/C/D 等级。"""
    for grade, low in thresholds or GRADE_THRESHOLDS:
        if score >= low:
            return grade
    return "D"


def _num(v) -> float | None:
    try:
        if v is None:
            return None
        return float(v)
    except (TypeError, ValueError):
        return None


def score_record(rec: ImageRecord, cfg: Config) -> None:
    """计算单张图的 final_score / grade。只读 tech / aesthetic / ai，写 scores。"""
    parts: dict[str, float] = {}

    if rec.tech:
        v = _num(rec.tech.get("tech_score"))
        if v is not None:
            parts["tech"] = v
    if rec.aesthetic:
        v = _num(rec.aesthetic.get("aesthetic_score"))
        if v is not None:
            parts["aesthetic"] = v
    if rec.ai and rec.ai.get("ok"):
        v = _num(rec.ai.get("content_score"))
        if v is not None:
            parts["content"] = v
        v = _num(rec.ai.get("semantic_score"))
        if v is not None:
            parts["semantic"] = v

    rec.scores = {k: round(v, 2) for k, v in parts.items()}
    if not parts:
        rec.final_score = 0.0
        rec.grade = "D"
        return

    weights = cfg.resolved_weights()
    total_w = sum(weights.get(k, 0.0) for k in parts)
    if total_w <= 0:
        total_w = float(len(parts))
        final = sum(parts.values()) / total_w
    else:
        final = sum(parts[k] * weights.get(k, 0.0) for k in parts) / total_w
    rec.final_score = round(max(0.0, min(100.0, final)), 2)
    rec.grade = grade_of(rec.final_score)


def sort_records(records: list[ImageRecord]) -> list[ImageRecord]:
    """稳定排序：final_score 降序，其次 tech 降序，最后按路径。"""
    def key(r: ImageRecord):
        return (
            -r.final_score,
            -(r.scores.get("tech", 0.0)),
            r.path.lower(),
        )
    return sorted(records, key=key)


def apply_selection(records: list[ImageRecord], cfg: Config) -> None:
    """决定每张图的 verdict。调用前应已算完 final_score 并完成去重标记。

    规则：
      - error 保持 error
      - duplicate 保持 duplicate（不参与排名）
      - 其余按 final_score 排序：
          * 满足 min_score（若 enforce_min_score）且排名 <= top（若 top 给定）→ selected
          * 否则 rejected，并写原因
    """
    ranked = [r for r in records if r.ok and r.verdict != "duplicate"]
    ranked = sort_records(ranked)

    limit = cfg.top if (cfg.top is not None and cfg.top > 0) else None
    for i, rec in enumerate(ranked, start=1):
        rec.rank = i
        rec.reasons = [x for x in rec.reasons if not x.startswith(("低于门槛", "超出 top"))]
        if rec.error:
            rec.verdict = "error"
            continue
        if rec.verdict == "duplicate":
            continue
        if cfg.enforce_min_score and rec.final_score < cfg.min_score:
            rec.verdict = "rejected"
            rec.reasons.append(f"低于门槛 {cfg.min_score:.0f}（{rec.final_score:.1f}）")
            continue
        if limit is not None and i > limit:
            rec.verdict = "rejected"
            rec.reasons.append(f"超出 top {limit}（排名 {i}）")
            continue
        rec.verdict = "selected"


def summarize(records: list[ImageRecord]) -> dict[str, int]:
    """统计各 verdict / 等级数量，供报告与控制台使用。"""
    out: dict[str, int] = {}
    for key in ("selected", "rejected", "duplicate", "error", "candidate"):
        out[key] = sum(1 for r in records if r.verdict == key)
    out["total"] = len(records)
    for grade in ("S", "A", "B", "C", "D"):
        out[f"grade_{grade}"] = sum(1 for r in records if r.grade == grade)
    return out
