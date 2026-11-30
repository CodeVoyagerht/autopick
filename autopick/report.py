# -*- coding: utf-8 -*-
"""报告输出：CSV / JSON / 自包含 HTML / 控制台摘要（接口见 docs/CONTRACT.md 3.4）。

设计要点
--------
- CSV：UTF-8（``newline=""``），固定列顺序，便于 Excel / pandas 直接读取；
- JSON：UTF-8，含 ``generated_at`` / ``count`` / ``summary`` / ``records``；
- HTML：**单文件、离线可双击打开**。缩略图以 ``data:image/jpeg;base64`` 内嵌，
  不使用任何 CDN / 外部字体 / 外链脚本；只给 ``selected`` / ``candidate`` 生成
  缩略图，其余显示 CSS 占位块以控制文件体积；点击缩略图可放大（lightbox）。
- 控制台摘要：中文统计，便于命令行直接查看结果。
"""
from __future__ import annotations

import base64
import csv
import html
import io
import json
import os
import time
from typing import Any, Sequence

from PIL import Image, ImageOps

from .models import ImageRecord
from .scoring import format_key, summarize
from .util import ensure_dir, human_size, safe_filename

#: CSV 表头（顺序即契约，见 docs/CONTRACT.md 3.4）。
CSV_HEADER: list[str] = [
    "rank",
    "verdict",
    "grade",
    "final_score",
    "tech_score",
    "aesthetic_score",
    "content_score",
    "semantic_score",
    "width",
    "height",
    "pixels",
    "fmt",
    "rel",
    "duplicate_of",
    "reasons",
]

#: 报告里生成缩略图的 verdict（控制 HTML 体积）。
_THUMB_VERDICTS = ("selected", "candidate")

_VERDICT_LABELS: dict[str, str] = {
    "selected": "精选",
    "candidate": "候选",
    "rejected": "淘汰",
    "duplicate": "重复",
    "error": "坏图",
}

_GRADE_ORDER = ("S", "A", "B", "C", "D")

#: HTML 内嵌 CSS（无任何外部依赖）。
_CSS = """
:root{color-scheme:light}
*{box-sizing:border-box}
html,body{margin:0;padding:0}
body{padding:24px 20px 40px;background:#f5f6f8;color:#1f2937;
  font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","Microsoft YaHei",sans-serif;
  font-size:14px;line-height:1.5}
header{max-width:1400px;margin:0 auto 18px}
h1{margin:0 0 4px;font-size:22px;font-weight:700}
.sub{color:#6b7280;font-size:13px}
.stats{display:flex;flex-wrap:wrap;gap:10px;margin:16px 0}
.stat{background:#fff;border:1px solid #e5e7eb;border-radius:10px;padding:10px 16px;min-width:92px;
  box-shadow:0 1px 2px rgba(16,24,40,.04)}
.stat b{display:block;font-size:20px;line-height:1.2}
.stat span{color:#6b7280;font-size:12px}
.stat.ok b{color:#15803d}.stat.warn b{color:#b45309}.stat.bad b{color:#b91c1c}
.grades{display:flex;flex-wrap:wrap;gap:8px;margin:4px 0 0;color:#4b5563;font-size:12px}
.formats{display:flex;flex-wrap:wrap;gap:6px;margin:6px 0 0}
.fmtchip{display:inline-flex;align-items:center;gap:4px;font-style:normal;font-size:11px;font-weight:600;color:#1d4ed8;background:#eff6ff;border:1px solid #dbeafe;border-radius:999px;padding:1px 8px}
.fmtchip b{font-variant-numeric:tabular-nums}
.grades i{font-style:normal;background:#fff;border:1px solid #e5e7eb;border-radius:999px;padding:2px 10px}
.wall{max-width:1400px;margin:0 auto;display:grid;gap:14px;
  grid-template-columns:repeat(auto-fill,minmax(248px,1fr))}
.card{background:#fff;border:1px solid #e5e7eb;border-radius:12px;overflow:hidden;
  box-shadow:0 1px 3px rgba(16,24,40,.06);display:flex;flex-direction:column;
  border-top:4px solid #9ca3af}
.card.v-selected{border-top-color:#16a34a}.card.v-candidate{border-top-color:#2563eb}
.card.v-rejected{border-top-color:#9ca3af;opacity:.85}
.card.v-duplicate{border-top-color:#f59e0b}.card.v-error{border-top-color:#ef4444}
.thumb{position:relative;aspect-ratio:4/3;background:#eef0f3;cursor:zoom-in;overflow:hidden}
.thumb img{width:100%;height:100%;object-fit:cover;display:block}
.thumb .badge{position:absolute;top:8px;left:8px;color:#fff;font-size:12px;font-weight:600;
  padding:2px 9px;border-radius:999px;background:#6b7280}
.v-selected .badge{background:#16a34a}.v-candidate .badge{background:#2563eb}
.v-rejected .badge{background:#6b7280}.v-duplicate .badge{background:#d97706}
.v-error .badge{background:#dc2626}
.ph{width:100%;height:100%;display:flex;flex-direction:column;align-items:center;justify-content:center;
  gap:2px;color:#9aa1ab;background:repeating-linear-gradient(45deg,#eef0f3,#eef0f3 10px,#e6e9ee 10px,#e6e9ee 20px)}
.ph b{font-size:13px;color:#6b7280}
.ph small{font-size:11px}
.meta{padding:10px 12px 12px;display:flex;flex-direction:column;gap:6px;flex:1}
.row1{display:flex;align-items:center;gap:8px}
.rank{color:#6b7280;font-size:12px;font-variant-numeric:tabular-nums}
.grade{font-weight:700;color:#111827;background:#f3f4f6;border-radius:4px;padding:0 6px;font-size:12px}
.fmt{font-size:11px;font-weight:600;color:#2563eb;background:#eff6ff;border-radius:4px;padding:0 5px;letter-spacing:.02em}
.final{margin-left:auto;font-size:20px;font-weight:700;color:#111827;font-variant-numeric:tabular-nums}
.final small{font-size:11px;font-weight:400;color:#9ca3af;margin-left:2px}
.name{font-size:12px;color:#4b5563;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.bars{display:flex;flex-direction:column;gap:4px;margin-top:2px}
.bar{display:flex;align-items:center;gap:6px;font-size:11px;color:#6b7280}
.bar .bl{width:28px;flex:none}
.bar i{flex:1;height:6px;background:#eef0f3;border-radius:3px;overflow:hidden}
.bar i b{display:block;height:100%;border-radius:3px;background:#93a4bd}
.bar i b.f-tech{background:#3b82f6}.bar i b.f-aesthetic{background:#8b5cf6}
.bar i b.f-content{background:#10b981}.bar i b.f-semantic{background:#f59e0b}
.bar em{width:30px;text-align:right;font-style:normal;font-variant-numeric:tabular-nums;color:#4b5563}
.reasons{font-size:11px;color:#6b7280;word-break:break-all}
footer{max-width:1400px;margin:28px auto 0;color:#9ca3af;font-size:12px;text-align:center}
.lightbox{position:fixed;inset:0;background:rgba(17,24,39,.86);display:none;flex-direction:column;
  align-items:center;justify-content:center;z-index:99;cursor:zoom-out;padding:24px}
.lightbox.open{display:flex}
.lightbox img{max-width:92vw;max-height:86vh;border-radius:6px;box-shadow:0 12px 40px rgba(0,0,0,.5);cursor:default}
.lightbox div{color:#d1d5db;font-size:13px;margin-top:10px;max-width:90vw;overflow:hidden;
  text-overflow:ellipsis;white-space:nowrap}
"""

#: HTML 内嵌交互脚本（无任何外部依赖）。
_JS = """
function openLightbox(src){
  var box=document.getElementById('lightbox');
  var img=document.getElementById('lightbox-img');
  var cap=document.getElementById('lightbox-cap');
  if(!box||!img)return;
  img.src=src;
  if(cap){cap.textContent='点击空白处或按 Esc 关闭';}
  box.classList.add('open');
}
function closeLightbox(ev){
  var box=document.getElementById('lightbox');
  if(!box||!box.classList.contains('open'))return;
  if(ev&&ev.target&&ev.target.id==='lightbox-img')return;
  box.classList.remove('open');
}
document.addEventListener('keydown',function(ev){
  if(ev.key==='Escape'){var b=document.getElementById('lightbox');if(b){b.classList.remove('open');}}
});
"""


# --------------------------------------------------------------------------- #
# 小工具
# --------------------------------------------------------------------------- #
def _num(v: Any, default: float = 0.0) -> float:
    """安全转 float。"""
    try:
        if v is None:
            return default
        return float(v)
    except (TypeError, ValueError):
        return default


def _fmt_score(v: Any, digits: int = 2) -> str:
    """分数格式化；None / 非法值返回空字符串。"""
    try:
        if v is None:
            return ""
        return f"{float(v):.{digits}f}"
    except (TypeError, ValueError):
        return ""


def _short_name(rec: ImageRecord) -> str:
    """报告中展示的相对路径（rel 优先，其次文件名）。"""
    return rec.rel or rec.name or os.path.basename(rec.path or "")


def _report_order(records: Sequence[ImageRecord]) -> list[ImageRecord]:
    """报告行序：rank 升序（rank<=0 的排最后，保持输入顺序，稳定排序）。"""
    def key(rec: ImageRecord) -> int:
        rank = int(rec.rank or 0)
        return rank if rank > 0 else 1 << 30

    return sorted(records, key=key)


# --------------------------------------------------------------------------- #
# CSV
# --------------------------------------------------------------------------- #
def write_csv(records: list[ImageRecord], path: str) -> None:
    """写 UTF-8 CSV 报告（带 BOM，``newline=""``，列顺序见 :data:`CSV_HEADER`）。

    每行对应一张图；``reasons`` 用 ``" | "`` 连接。文件不存在时自动创建父目录。

    用 ``utf-8-sig`` 而不是 ``utf-8``：Windows 中文环境下 Excel 双击打开
    无 BOM 的 UTF-8 CSV 会按 GBK 解码，中文文件名与原因列全是乱码。
    """
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(CSV_HEADER)
        for rec in _report_order(records):
            scores = rec.scores or {}
            writer.writerow(
                [
                    int(rec.rank or 0),
                    rec.verdict or "",
                    rec.grade or "",
                    _fmt_score(rec.final_score),
                    _fmt_score(scores.get("tech")),
                    _fmt_score(scores.get("aesthetic")),
                    _fmt_score(scores.get("content")),
                    _fmt_score(scores.get("semantic")),
                    int(rec.width or 0),
                    int(rec.height or 0),
                    int(rec.pixels or 0),
                    format_key(rec),
                    _short_name(rec),
                    rec.duplicate_of or "",
                    " | ".join(str(x) for x in (rec.reasons or [])),
                ]
            )


# --------------------------------------------------------------------------- #
# JSON
# --------------------------------------------------------------------------- #
def write_json(records: list[ImageRecord], path: str) -> None:
    """写 UTF-8 JSON 报告。

    顶层字段：``generated_at``（本地时间字符串）、``count``、``summary``
    （各 verdict / 等级计数）、``records``（``ImageRecord.to_dict()`` 列表）。
    """
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    payload: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "count": len(records),
        "summary": summarize(records),
        "records": [rec.to_dict() for rec in records],
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2, default=str)


# --------------------------------------------------------------------------- #
# HTML
# --------------------------------------------------------------------------- #
def _thumb_data_uri(
    rec: ImageRecord, thumb_side: int, thumb_dir: str | None, index: int
) -> str | None:
    """生成缩略图的 base64 data URI；不适合/读取失败时返回 None（由调用方放占位块）。

    只有 verdict 为 ``selected`` / ``candidate`` 且原图可读时才生成。若给了
    ``thumb_dir``，同时把 JPEG 缩略图落盘一份便于复用（HTML 仍内嵌，保证单文件）。
    """
    if rec.verdict not in _THUMB_VERDICTS or rec.error is not None:
        return None
    src = rec.path or ""
    if not src or not os.path.isfile(src):
        return None
    try:
        with Image.open(src) as im:
            im = ImageOps.exif_transpose(im) or im
            rgb = im.convert("RGB")
            side = max(16, int(thumb_side))
            rgb.thumbnail((side, side), Image.LANCZOS)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=82, optimize=True)
            data = buf.getvalue()
    except Exception:  # noqa: BLE001 - 单张缩略图失败不能影响整份报告
        return None

    if thumb_dir:
        try:
            ensure_dir(thumb_dir)
            base = safe_filename(rec.name or os.path.basename(src) or f"thumb_{index}")
            stem = os.path.splitext(base)[0] or f"thumb_{index}"
            # 保留原扩展名不必要，统一 JPEG
            fn = f"{index:04d}_{stem}.jpg"
            with open(os.path.join(thumb_dir, fn), "wb") as fh:
                fh.write(data)
        except OSError:
            pass

    return "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")


def _render_score_bars(rec: ImageRecord) -> str:
    """渲染 tech / aesthetic / content / semantic 四项分数条。"""
    items = (
        ("技术", "tech"),
        ("审美", "aesthetic"),
        ("内容", "content"),
        ("语义", "semantic"),
    )
    parts: list[str] = []
    scores = rec.scores or {}
    for label, key in items:
        value = scores.get(key)
        if value is None:
            width, text = 0.0, "—"
        else:
            num = _num(value)
            width = max(0.0, min(100.0, num))
            text = f"{num:.1f}"
        parts.append(
            f'<div class="bar"><span class="bl">{label}</span>'
            f'<i><b class="f-{key}" style="width:{width:.1f}%"></b></i>'
            f"<em>{text}</em></div>"
        )
    return "".join(parts)


def _render_card(rec: ImageRecord, thumb_uri: str | None, index: int) -> str:
    """渲染单张图片卡片。"""
    verdict = rec.verdict or "candidate"
    label = _VERDICT_LABELS.get(verdict, verdict)
    name = html.escape(_short_name(rec) or "(未知)")
    score_text = _fmt_score(rec.final_score, 1)
    rank = int(rec.rank or 0)
    # rank=0 的是重复图/坏图（不参加排名）。以前用卡片序号兜底，重复图会显示
    # "#8"，很容易被读成「排名第 8」。这里改成明确标签。
    if rank > 0:
        rank_text = f"#{rank}"
    elif verdict == "duplicate":
        rank_text = "重复"
    elif verdict == "error":
        rank_text = "坏图"
    else:
        rank_text = f"#{index}"
    grade = html.escape(rec.grade or "-")

    if thumb_uri:
        preview = (
            f'<img src="{thumb_uri}" alt="{name}" loading="lazy" '
            f"onclick=\"openLightbox(this.src)\">"
        )
    else:
        preview = f'<div class="ph"><b>{html.escape(label)}</b><small>未生成缩略图</small></div>'

    reasons = " · ".join(str(x) for x in (rec.reasons or []))
    if rec.duplicate_of:
        reasons = (reasons + " · " if reasons else "") + f"同组保留：{rec.duplicate_of}"
    reasons_html = (
        f'<div class="reasons">{html.escape(reasons)}</div>' if reasons else ""
    )
    fmt_text = html.escape(format_key(rec))

    return (
        f'<article class="card v-{html.escape(verdict)}" data-verdict="{html.escape(verdict)}" '
        f'data-score="{_fmt_score(rec.final_score)}">'
        f'<div class="thumb">{preview}<span class="badge">{html.escape(label)}</span></div>'
        f'<div class="meta">'
        f'<div class="row1"><span class="rank">{rank_text}</span>'
        f'<span class="grade">{grade}</span>'
        f'<span class="fmt">{fmt_text}</span>'
        f'<span class="final">{score_text}<small>分</small></span></div>'
        f'<div class="name" title="{name}">{name}</div>'
        f'<div class="bars">{_render_score_bars(rec)}</div>'
        f"{reasons_html}"
        f"</div></article>"
    )


def _render_stats(records: Sequence[ImageRecord], summary: dict[str, int]) -> str:
    """渲染顶部统计卡片 + 等级分布。"""
    usable = [r for r in records if r.error is None]
    avg = sum(_num(r.final_score) for r in usable) / len(usable) if usable else 0.0
    cards = (
        ("总数", summary.get("total", len(records)), ""),
        ("精选", summary.get("selected", 0), " ok"),
        ("淘汰", summary.get("rejected", 0), ""),
        ("重复", summary.get("duplicate", 0), " warn"),
        ("坏图", summary.get("error", 0), " bad"),
        ("平均分", f"{avg:.1f}", ""),
    )
    stat_html = "".join(
        f'<div class="stat{cls}"><b>{html.escape(str(value))}</b><span>{html.escape(title)}</span></div>'
        for title, value, cls in cards
    )
    grades = "".join(
        f"<i>{grade} {summary.get(f'grade_{grade}', 0)}</i>" for grade in _GRADE_ORDER
    )
    formats = summary.get("formats") or {}
    fmt_html = ""
    if formats:
        chips = "".join(
            f'<i class="fmtchip">{html.escape(str(k))} <b>{v}</b></i>'
            for k, v in sorted(formats.items(), key=lambda kv: (-kv[1], str(kv[0])))
        )
        fmt_html = f'<div class="formats">{chips}</div>'
    return (
        f'<div class="stats">{stat_html}</div><div class="grades">{grades}</div>{fmt_html}'
    )


def write_html(
    records: list[ImageRecord],
    path: str,
    title: str = "自动挑图报告",
    thumb_dir: str | None = None,
    thumb_side: int = 360,
) -> None:
    """写单文件离线 HTML 报告。

    内容：
      - 顶部统计卡片（总数 / 精选 / 淘汰 / 重复 / 坏图 / 平均分）与等级分布；
      - 按 ``final_score`` 降序的卡片墙；
      - 每张卡片显示 tech / aesthetic / content / semantic 四项分数条、verdict 色标；
      - 点击缩略图放大（lightbox，Esc 关闭）。

    体积控制：只有 ``verdict in ('selected', 'candidate')`` 且原图可读时才内嵌
    base64 缩略图（JPEG），其余是 CSS 占位块；全部 CSS/JS 内联，无任何 CDN 依赖，
    UTF-8 编码，可离线双击打开。``thumb_dir`` 非空时额外把缩略图落盘到该目录。
    """
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    summary = summarize(records)
    ordered = sorted(
        records,
        key=lambda r: (-_num(r.final_score), -_num((r.scores or {}).get("tech")), r.path.lower()),
    )

    cards: list[str] = []
    thumb_count = 0
    for index, rec in enumerate(ordered, 1):
        uri = _thumb_data_uri(rec, thumb_side, thumb_dir, index)
        if uri:
            thumb_count += 1
        cards.append(_render_card(rec, uri, index))

    generated = time.strftime("%Y-%m-%d %H:%M:%S")
    doc = "\n".join(
        [
            "<!DOCTYPE html>",
            "<html>",
            "<head>",
            '<meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width, initial-scale=1">',
            f"<title>{html.escape(title)}</title>",
            f"<style>{_CSS}</style>",
            "</head>",
            "<body>",
            "<header>",
            f"<h1>{html.escape(title)}</h1>",
            f'<div class="sub">生成时间：{html.escape(generated)} · 共 {len(records)} 张 · '
            f'内嵌缩略图 {thumb_count} 张（其余为占位块）</div>',
            _render_stats(ordered, summary),
            "</header>",
            f'<main class="wall">{"".join(cards)}</main>',
            '<div id="lightbox" class="lightbox" onclick="closeLightbox(event)">'
            '<img id="lightbox-img" alt="放大预览"><div id="lightbox-cap"></div></div>',
            f"<script>{_JS}</script>",
            '<footer>autopick 自动挑图报告 · 缩略图已 base64 内嵌，本文件可离线打开</footer>',
            "</body>",
            "</html>",
        ]
    )
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(doc)


# --------------------------------------------------------------------------- #
# 控制台摘要
# --------------------------------------------------------------------------- #
def print_summary(records: list[ImageRecord], out_dir: str) -> None:
    """在控制台打印中文摘要：总数 / 选中 / 淘汰 / 重复 / 坏图 / 等级分布 / 输出路径。"""
    summary = summarize(records)
    print()
    print("=" * 62)
    print(f"自动挑图结果摘要 · 总数 {summary.get('total', len(records))} 张")
    print(
        f"  选中 {summary.get('selected', 0)} 张 | "
        f"淘汰 {summary.get('rejected', 0)} 张 | "
        f"重复 {summary.get('duplicate', 0)} 张 | "
        f"坏图 {summary.get('error', 0)} 张"
    )
    print(
        "  等级分布："
        + " / ".join(f"{grade} {summary.get(f'grade_{grade}', 0)}" for grade in _GRADE_ORDER)
    )
    usable = [r for r in records if r.error is None]
    if usable:
        avg = sum(_num(r.final_score) for r in usable) / len(usable)
        best = max(usable, key=lambda r: _num(r.final_score))
        print(f"  平均分 {avg:.2f} · 最高分 {_num(best.final_score):.2f}（{_short_name(best)}）")
    print(f"  输出目录：{os.path.abspath(out_dir)}")
    for filename in ("report.html", "report.csv", "report.json"):
        full = os.path.join(out_dir, filename)
        if os.path.isfile(full):
            print(f"    {filename}  {human_size(os.path.getsize(full))}")
    print("=" * 62)
