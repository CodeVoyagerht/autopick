# -*- coding: utf-8 -*-
"""report.py 的单元测试（合成图落盘 + 直接构造 ImageRecord，不依赖真实照片）。

覆盖点（对应 docs/CONTRACT.md 四、测试要求）：
- CSV：行数 = 记录数 + 1、表头正确、UTF-8 可读回、reasons 用 " | " 连接；
- JSON：generated_at / count / summary / records 字段齐全且 UTF-8 可读回；
- HTML：含 ``<html>``、``data:image/`` 内嵌缩略图、分数文本、lightbox，
  且无任何外部 CDN / http 引用、UTF-8 可读回、离线单文件；
- print_summary：中文摘要包含总数 / 选中 / 淘汰 / 重复 / 坏图 / 等级 / 输出路径。
"""
from __future__ import annotations

import contextlib
import csv
import io
import json
import os
import shutil
import sys

# 允许以 `python tests/test_report.py` 或 run_tests.py 两种方式运行
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_HERE, _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fixtures
from autopick import report
from autopick.models import ImageRecord


# --------------------------------------------------------------------------- #
# 测试辅助
# --------------------------------------------------------------------------- #
def _make_record(
    path: str,
    rel: str,
    *,
    verdict: str,
    final_score: float,
    rank: int = 0,
    grade: str = "B",
    scores: dict[str, float] | None = None,
    reasons: list[str] | None = None,
    duplicate_of: str | None = None,
    group_id: str | None = None,
    error: str | None = None,
    width: int = 256,
    height: int = 256,
) -> ImageRecord:
    """构造一条测试用 ImageRecord。"""
    rec = ImageRecord(
        path=path,
        rel=rel,
        name=os.path.basename(rel) or "x.png",
        size=2048,
        width=width,
        height=height,
        verdict=verdict,
        final_score=final_score,
        rank=rank,
        grade=grade,
        reasons=list(reasons or []),
        duplicate_of=duplicate_of,
        group_id=group_id,
        error=error,
    )
    rec.scores = dict(
        scores
        if scores is not None
        else {"tech": 80.0, "aesthetic": 70.0, "content": 60.0, "semantic": 50.0}
    )
    return rec


def _dataset(tmpdir: str) -> tuple[list[ImageRecord], dict[str, str]]:
    """生成一组覆盖各 verdict 的记录 + 对应的真实 PNG（缩略图能读）。"""
    img_dir = os.path.join(tmpdir, "imgs")
    os.makedirs(img_dir, exist_ok=True)
    path_a = fixtures.write(fixtures.make_scene(seed=5, size=256), os.path.join(img_dir, "a.png"))
    path_b = fixtures.write(fixtures.make_scene(seed=6, size=256), os.path.join(img_dir, "b.png"))
    path_c = fixtures.write(fixtures.make_scene(seed=7, size=256), os.path.join(img_dir, "c.png"))
    missing = os.path.join(img_dir, "missing.png")

    rec_selected = _make_record(
        path_a,
        "sub/a.png",
        verdict="selected",
        final_score=88.5,
        rank=1,
        grade="A",
        scores={"tech": 90.0, "aesthetic": 85.0, "content": 88.0, "semantic": 91.0},
        reasons=["构图优秀", "曝光准确"],
    )
    rec_candidate = _make_record(
        path_b,
        "sub/b.png",
        verdict="candidate",
        final_score=76.25,
        rank=2,
        grade="B",
        scores={"tech": 77.5, "aesthetic": 74.0, "content": 76.0, "semantic": 75.5},
        reasons=["主体清晰"],
    )
    rec_rejected = _make_record(
        path_c,
        "sub/c.png",
        verdict="rejected",
        final_score=52.0,
        rank=3,
        grade="D",
        scores={"tech": 50.0, "aesthetic": 52.0, "content": 54.0, "semantic": 53.0},
        reasons=["低于门槛 60（52.0）"],
    )
    rec_duplicate = _make_record(
        path_b,
        "sub/b_dup.png",
        verdict="duplicate",
        final_score=75.0,
        grade="B",
        scores={"tech": 76.0, "aesthetic": 73.0, "content": 75.0, "semantic": 74.0},
        reasons=["重复：保留 sub/a.png"],
        duplicate_of=path_a,
        group_id="g1",
    )
    rec_error = _make_record(
        missing,
        "坏图.png",
        verdict="error",
        final_score=0.0,
        grade="D",
        reasons=["解码失败: FileNotFoundError"],
        error="解码失败: FileNotFoundError",
    )
    rec_missing_thumb = _make_record(
        missing,
        "缺失缩略图.png",
        verdict="candidate",
        final_score=65.0,
        rank=4,
        grade="C",
        scores={"tech": 65.0, "aesthetic": 66.0, "content": 0.0, "semantic": 0.0},
        reasons=["缩略图读取失败时应显示占位块"],
    )
    records = [
        rec_selected,
        rec_candidate,
        rec_rejected,
        rec_duplicate,
        rec_error,
        rec_missing_thumb,
    ]
    paths = {"a": path_a, "b": path_b, "c": path_c, "missing": missing}
    return records, paths


@contextlib.contextmanager
def _tempdir():
    """临时目录上下文（测试结束清理）。"""
    tmp = fixtures.temp_dir()
    try:
        yield tmp
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# --------------------------------------------------------------------------- #
# CSV
# --------------------------------------------------------------------------- #
def test_write_csv_header_rows_and_utf8() -> None:
    """CSV 行数 = 记录数 + 1，表头正确，UTF-8 可读回，reasons 用 " | " 连接。"""
    with _tempdir() as tmp:
        records, paths = _dataset(tmp)
        path = os.path.join(tmp, "report.csv")
        report.write_csv(records, path)

        assert os.path.isfile(path) and os.path.getsize(path) > 0
        # 文件带 UTF-8 BOM（Excel 双击打开中文不乱码），读回用 utf-8-sig
        with open(path, "r", encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.reader(fh))

        assert len(rows) == len(records) + 1, f"CSV 行数应为 {len(records) + 1}，实际 {len(rows)}"
        assert rows[0] == report.CSV_HEADER, f"表头不符：{rows[0]}"

        # 数据行按 rank 升序：rank=1 的应在第一条
        assert rows[1][0] == "1" and rows[1][12] == "sub/a.png"
        assert rows[1][3] == "88.50"
        assert rows[1][4] == "90.00"
        assert rows[1][11] == "PNG", f"fmt 列应为 PNG，实际 {rows[1][11]}"
        assert rows[1][14] == "构图优秀 | 曝光准确", f"reasons 连接不符：{rows[1][14]}"
        assert rows[1][8] == "256" and rows[1][9] == "256" and rows[1][10] == "65536"

        # duplicate 行的 duplicate_of 必须指向胜者 path
        dup_row = next(row for row in rows[1:] if row[1] == "duplicate")
        assert dup_row[13] == paths["a"], f"duplicate_of 不符：{dup_row[13]}"

        # 整份文件按 UTF-8 文本读回，中文不能乱码
        with open(path, "r", encoding="utf-8") as fh:
            text = fh.read()
        assert "构图优秀" in text and "低于门槛" in text


def test_write_csv_empty_records() -> None:
    """空记录列表也要写出合法 CSV（只有表头）。"""
    with _tempdir() as tmp:
        path = os.path.join(tmp, "report.csv")
        report.write_csv([], path)
        with open(path, "r", encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.reader(fh))
        assert len(rows) == 1
        assert rows[0] == report.CSV_HEADER


# --------------------------------------------------------------------------- #
# JSON
# --------------------------------------------------------------------------- #
def test_write_json_fields_and_roundtrip() -> None:
    """JSON 必含 generated_at / count / summary / records，且 UTF-8 可读回。"""
    with _tempdir() as tmp:
        records, _ = _dataset(tmp)
        path = os.path.join(tmp, "report.json")
        report.write_json(records, path)

        with open(path, "r", encoding="utf-8") as fh:
            text = fh.read()
        assert "构图优秀" in text, "ensure_ascii=False 时中文应原样写入"
        data = json.loads(text)

        for key in ("generated_at", "count", "summary", "records"):
            assert key in data, f"JSON 缺少字段 {key}"
        assert data["count"] == len(records)
        assert len(data["records"]) == len(records)
        assert data["records"][0]["path"] == records[0].path
        assert data["records"][0]["reasons"] == ["构图优秀", "曝光准确"]
        assert data["summary"]["selected"] == 1
        assert data["summary"]["duplicate"] == 1
        assert data["summary"]["error"] == 1
        assert data["summary"]["total"] == len(records)
        assert isinstance(data["generated_at"], str) and data["generated_at"]


# --------------------------------------------------------------------------- #
# HTML
# --------------------------------------------------------------------------- #
def test_write_html_single_file_offline() -> None:
    """HTML 含 <html> / data URI / 分数文本 / lightbox，无外链，UTF-8 可读回。"""
    with _tempdir() as tmp:
        records, paths = _dataset(tmp)
        path = os.path.join(tmp, "report.html")
        thumb_dir = os.path.join(tmp, "thumbs")
        report.write_html(
            records, path, title="自动挑图报告 · 单元测试", thumb_dir=thumb_dir, thumb_side=120
        )

        assert os.path.isfile(path)
        size = os.path.getsize(path)
        assert size > 1000, f"HTML 体积异常（{size} 字节）"
        with open(path, "r", encoding="utf-8") as fh:
            doc = fh.read()

        # 基本结构
        assert "<html>" in doc, "必须包含 <html> 标签"
        assert "<!DOCTYPE html>" in doc
        assert 'charset="utf-8"' in doc.lower()
        assert doc.rstrip().endswith("</html>")
        assert "自动挑图报告 · 单元测试" in doc

        # 缩略图 base64 内嵌：只有 selected / candidate 且图片可读的 2 张
        assert "data:image/jpeg;base64," in doc
        assert doc.count("data:image/") == 2, (
            f"只应对 selected/candidate 且可读的图生成缩略图，实际 {doc.count('data:image/')} 张"
        )
        # 其余 4 张（rejected/duplicate/error/读图失败）用占位块
        assert doc.count('class="ph"') == 4, "不可生成缩略图的记录应使用 CSS 占位块"

        # 分数文本与四项分数条
        assert "88.5" in doc, "应展示 final_score 文本"
        assert "76.2" in doc, "应展示 final_score 文本（保留 1 位小数）"
        assert "技术" in doc and "审美" in doc and "内容" in doc and "语义" in doc
        assert "90.0" in doc and "85.0" in doc, "应展示 tech/aesthetic 分数文本"

        # verdict 色标 / 文案
        for label in ("精选", "候选", "淘汰", "重复", "坏图"):
            assert label in doc, f"缺少 verdict 文案：{label}"

        # lightbox 交互
        assert "lightbox" in doc and "openLightbox" in doc and "closeLightbox" in doc

        # 离线自包含：无 CDN / 外链 / 外部脚本
        for bad in ("http://", "https://", "cdn.", "<script src", "<link "):
            assert bad not in doc, f"HTML 不应包含外部依赖：{bad!r}"

        # thumb_dir 落盘
        assert os.path.isdir(thumb_dir)
        thumbs = [f for f in os.listdir(thumb_dir) if f.lower().endswith(".jpg")]
        assert len(thumbs) == 2, f"thumb_dir 应落盘 2 张缩略图，实际 {thumbs}"


def test_write_html_empty_records() -> None:
    """空记录也能生成合法 HTML（统计为 0，无卡片）。"""
    with _tempdir() as tmp:
        path = os.path.join(tmp, "empty.html")
        report.write_html([], path)
        with open(path, "r", encoding="utf-8") as fh:
            doc = fh.read()
        assert "<html>" in doc and "</html>" in doc
        assert "data:image/" not in doc
        assert "总数" in doc


# --------------------------------------------------------------------------- #
# 控制台摘要
# --------------------------------------------------------------------------- #
def test_print_summary() -> None:
    """控制台摘要包含中文统计关键字与输出路径。"""
    with _tempdir() as tmp:
        records, _ = _dataset(tmp)
        # 造一个 report.html 让摘要能列出体积
        with open(os.path.join(tmp, "report.html"), "w", encoding="utf-8") as fh:
            fh.write("x")

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            report.print_summary(records, tmp)
        out = buf.getvalue()

        for keyword in ("总数", "选中", "淘汰", "重复", "坏图", "等级分布", "输出目录"):
            assert keyword in out, f"摘要缺少关键字：{keyword}"
        assert tmp in out, "摘要必须包含输出路径"
        assert "report.html" in out
        assert "选中 1" in out and "坏图 1" in out


if __name__ == "__main__":  # 便于单独运行：python tests/test_report.py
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
