# -*- coding: utf-8 -*-
"""综合评分与筛选：把各模块分数加权成 final_score，并决定最终 verdict。

权重来源 cfg.weights（缺省见 config.DEFAULT_WEIGHTS）；某个维度不可用（例如没配 AI）
时，权重按剩余可用维度**比例重分配**，保证不同批次的 final_score 在同一尺度上可比。
"""
from __future__ import annotations

import math
import os
from typing import Any

from .config import Config, GRADE_THRESHOLDS
from .models import ImageRecord

# 自动门槛（--auto-threshold）：分数降序里找最大间隔，间隔够大才认为有「断崖」。
# 实测三批各 10 张：全是好片的一组最大间隔 2.7 分（不该切），
# 好坏混杂的一组最大间隔 14.0 分（明显该在 75.9 处切），塌陷的一组 10.9 分。
_AUTO_GAP_MIN = 5.0
_AUTO_MIN_SAMPLE = 4


def grade_of(score: float, thresholds: list[tuple[str, float]] | None = None) -> str:
    """按分数返回 S/A/B/C/D 等级。"""
    for grade, low in thresholds or GRADE_THRESHOLDS:
        if score >= low:
            return grade
    return "D"


def auto_cutoff(
    scores: list[float],
    min_gap: float = _AUTO_GAP_MIN,
    min_sample: int = _AUTO_MIN_SAMPLE,
) -> float | None:
    """在降序分数里找最大断崖，返回断崖之上那张的最低分（可当门槛用）。

    找最大间隔是「挑最好的一批」最直接的启发式：分数连续时没有断崖（返回 None，
    调用方不该切）；有明显一批掉队时，最大间隔正好落在两批之间。

    参数：
      - ``min_gap``：最大间隔小于它就不认为有断崖（默认 5 分）；
      - ``min_sample``：样本少于它不做判断（太少没有分布可言）。

    返回值是**门槛**（>= 它才留下），正好等于断崖上方那个分数，保证至少保留一张。
    """
    if not scores or len(scores) < min_sample:
        return None
    ordered = sorted(scores, reverse=True)
    best_gap = 0.0
    best_idx = -1
    for i in range(len(ordered) - 1):
        gap = ordered[i] - ordered[i + 1]
        if gap > best_gap:
            best_gap, best_idx = gap, i
    if best_gap < min_gap or best_idx < 0:
        return None
    return ordered[best_idx]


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
          * 满足门槛（见下）且排名 <= top（若 top 给定）→ selected
          * 否则 rejected，并写原因

    门槛有三档，可叠加（取最高）：
      - ``min_score``：绝对底线（``enforce_min_score=False`` 时不用）；
      - ``keep_pct > 0``：相对上限——只留分数最高的这一比例（分母是参与排名的图）；
      - ``auto_threshold``：自动断崖——分数有明显断层时，只留断层之上那批
        （``keep_pct`` 已给时忽略，因为按比例更明确）。
    """
    ranked = [r for r in records if r.ok and r.verdict != "duplicate"]
    ranked = sort_records(ranked)

    limit = cfg.top if (cfg.top is not None and cfg.top > 0) else None
    pct = float(getattr(cfg, "keep_pct", 0.0) or 0.0)
    pct_limit: int | None = None
    if pct > 0 and ranked:
        pct_limit = max(1, math.ceil(len(ranked) * pct / 100.0))
        limit = pct_limit if limit is None else min(limit, pct_limit)
    cutoff: float | None = None
    if bool(getattr(cfg, "auto_threshold", False)) and pct <= 0:
        cutoff = auto_cutoff([r.final_score for r in ranked])

    for i, rec in enumerate(ranked, start=1):
        rec.rank = i
        rec.reasons = [x for x in rec.reasons if not x.startswith(("低于门槛", "低于自动门槛", "超出 top", "超出 keep-pct"))]
        if rec.error:
            rec.verdict = "error"
            continue
        if rec.verdict == "duplicate":
            continue
        if cutoff is not None and rec.final_score < cutoff:
            rec.verdict = "rejected"
            rec.reasons.append(f"低于自动门槛 {cutoff:.1f}（{rec.final_score:.1f}）")
            continue
        if cfg.enforce_min_score and rec.final_score < cfg.min_score:
            rec.verdict = "rejected"
            rec.reasons.append(f"低于门槛 {cfg.min_score:.0f}（{rec.final_score:.1f}）")
            continue
        if limit is not None and i > limit:
            rec.verdict = "rejected"
            if pct_limit is not None and limit == pct_limit:
                rec.reasons.append(f"超出前 {pct:g}%（排名 {i}）")
            else:
                rec.reasons.append(f"超出 top {limit}（排名 {i}）")
            continue
        rec.verdict = "selected"


def format_key(rec: ImageRecord) -> str:
    """把一张图的格式整理成报告里展示的短标签。

    - 普通图：``JPEG`` → ``JPG``，其余用扩展名大写（``PNG`` / ``TIFF``…）；
    - RAW+JPG 配对：显示 ``JPG+CR3``（评分用 JPG，原件是 CR3）；
    - 独立 RAW：显示 ``CR3``（从内嵌预览评分）；
    - ``fmt`` 缺失时退回文件名扩展名。
    """
    fmt = (rec.fmt or "").strip()
    if fmt.startswith("RAW:"):
        label = fmt[4:] or "RAW"
    else:
        if not fmt:
            fmt = (os.path.splitext(rec.name or rec.path)[1] or "").lstrip(".").upper()
        label = {"JPEG": "JPG", "JPG": "JPG"}.get(fmt.upper(), fmt.upper() or "?")
    if rec.raw_path and not fmt.startswith("RAW:"):
        from .raw import raw_label

        label = f"{label}+{raw_label(rec.raw_path)}"
    return label


def summarize(records: list[ImageRecord]) -> dict[str, Any]:
    """统计各 verdict / 等级 / 格式数量，供报告与控制台使用。"""
    out: dict[str, Any] = {}
    for key in ("selected", "rejected", "duplicate", "error", "candidate"):
        out[key] = sum(1 for r in records if r.verdict == key)
    out["total"] = len(records)
    for grade in ("S", "A", "B", "C", "D"):
        out[f"grade_{grade}"] = sum(1 for r in records if r.grade == grade)
    formats: dict[str, int] = {}
    for rec in records:
        key = format_key(rec)
        formats[key] = formats.get(key, 0) + 1
    if formats:
        out["formats"] = formats
    return out
