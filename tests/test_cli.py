# -*- coding: utf-8 -*-
"""cli.py 端到端测试：完整流水线（扫描→分析→去重→筛选→输出报告）。

用 jobs=1 的顺序路径，避免测试进程里起多进程池的干扰。
"""
from __future__ import annotations

import json
import os

import fixtures


def _run_cli(argv: list[str]) -> int:
    from autopick.cli import main

    return main(argv)


def test_cli_end_to_end_offline():
    d = fixtures.temp_dir("autopick_cli_")
    fixtures.make_all(d)
    out = os.path.join(d, "out")

    rc = _run_cli(
        [
            d,
            "--out", out,
            "--jobs", "1",
            "--ai", "off",
            "--min-score", "0",
            "--no-html",
            "--verbose",
        ]
    )
    assert rc == 0, rc
    assert os.path.isdir(os.path.join(out, "selected"))
    assert os.path.isfile(os.path.join(out, "report.csv"))
    assert os.path.isfile(os.path.join(out, "report.json"))
    assert os.path.isfile(os.path.join(out, "run_meta.json"))

    with open(os.path.join(out, "run_meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    assert meta["tool"] == "autopick"
    assert meta["summary"]["total"] == 14
    assert "ai_api_key" not in meta["config"]

    with open(os.path.join(out, "report.csv"), "r", encoding="utf-8-sig", newline="") as f:
        rows = f.read().strip().splitlines()
    assert len(rows) == 15, len(rows)  # 表头 + 14 行

    # 精选目录里文件数量与 report 里 selected 数量一致
    selected = [r for r in os.listdir(os.path.join(out, "selected")) if r]
    with open(os.path.join(out, "report.json"), "r", encoding="utf-8") as f:
        rep = json.load(f)
    n_selected = sum(1 for r in rep["records"] if r["verdict"] == "selected")
    assert len(selected) == n_selected


def test_cli_dry_run_writes_nothing():
    d = fixtures.temp_dir("autopick_cli_dry_")
    fixtures.make_all(d)
    out = os.path.join(d, "out_dry")
    rc = _run_cli([d, "--out", out, "--jobs", "1", "--ai", "off", "--dry-run", "--min-score", "0"])
    assert rc == 0
    assert not os.path.exists(os.path.join(out, "report.csv"))


def test_cli_missing_src_returns_2():
    rc = _run_cli(["Z:/definitely/not/exists/autopick_xyz"])
    assert rc == 2


def test_cli_top_limit():
    d = fixtures.temp_dir("autopick_cli_top_")
    fixtures.make_all(d)
    out = os.path.join(d, "out_top")
    rc = _run_cli(
        [d, "--out", out, "--jobs", "1", "--ai", "off", "--min-score", "0", "--top", "2", "--no-copy"]
    )
    assert rc == 0
    with open(os.path.join(out, "report.json"), "r", encoding="utf-8") as f:
        rep = json.load(f)
    n_selected = sum(1 for r in rep["records"] if r["verdict"] == "selected")
    assert n_selected == 2, n_selected


def test_cli_ai_mock_scores_present():
    d = fixtures.temp_dir("autopick_cli_mock_")
    fixtures.make_all(d)
    out = os.path.join(d, "out_mock")
    rc = _run_cli(
        [d, "--out", out, "--jobs", "1", "--ai", "mock", "--min-score", "0", "--no-html", "--no-copy"]
    )
    assert rc == 0
    with open(os.path.join(out, "report.json"), "r", encoding="utf-8") as f:
        rep = json.load(f)
    for rec in rep["records"]:
        if rec["verdict"] != "error":
            assert rec["ai"] is not None, rec["rel"]
            assert rec["ai"]["ok"] is True, rec["rel"]
            assert 0.0 <= rec["scores"].get("content", 0.0) <= 100.0
