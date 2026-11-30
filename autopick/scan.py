# -*- coding: utf-8 -*-
"""目录扫描：把源目录里的图片枚举成 ImageRecord（只做轻量 stat，不做解码）。

对摄影师常见的「RAW+JPG 双存」做了配对：同目录、同文件名（扩展名不同）的
RAW 和 JPG 合成**一条记录** —— 用 JPG 评分（快、且是全幅），把 RAW 路径存进
``raw_path``，出片时一起带出来。不配对的话同一次拍摄会被算成两张、还要靠
去重兜底，而且 RAW 只能读内嵌预览、尺寸偏小会让分辨率分偏低。
"""
from __future__ import annotations

import os
from collections import defaultdict
from typing import Iterator

from .config import Config
from .models import ImageRecord
from .raw import RAW_EXTS
from .util import iter_image_files


def _pair_raw(records: list[ImageRecord]) -> tuple[list[ImageRecord], int]:
    """把同目录同名的 RAW + 非 RAW 合成一条记录。

    返回 (合并后的记录, 被并入的 RAW 数量)。规则：
    - 同目录同 stem（文件名去扩展名，大小写不敏感）才配对；
    - 一条 RAW 配一条非 RAW（JPG 优先，其次 PNG/TIF）；
    - 只配一对：多张非 RAW 同 stem 时保留第一个，其余原样留下；
    - 只有 RAW 没有 JPG 时原样保留（分析阶段走内嵌预览）。
    """
    by_dir: dict[str, dict[str, list[ImageRecord]]] = defaultdict(lambda: defaultdict(list))
    for rec in records:
        folder = os.path.dirname(rec.rel).lower()
        stem = os.path.splitext(rec.name)[0].lower()
        by_dir[folder][stem].append(rec)

    merged: list[ImageRecord] = []
    absorbed = 0
    for folder_map in by_dir.values():
        for group in folder_map.values():
            if len(group) == 1:
                merged.append(group[0])
                continue
            raws = [r for r in group if not r.raw_path and _is_raw(r.path)]
            others = [r for r in group if not _is_raw(r.path)]
            if not raws or not others:
                merged.extend(group)
                continue
            # 优先 JPEG（相机直出、体积小、解码快）
            others.sort(key=lambda r: (0 if os.path.splitext(r.name)[1].lower() in (".jpg", ".jpeg") else 1, r.name))
            keep = others[0]
            keep.raw_path = raws[0].path
            absorbed += 1
            merged.append(keep)
            merged.extend(others[1:])
            merged.extend(raws[1:])
    return merged, absorbed


def _is_raw(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in RAW_EXTS


def _only_fmt_ok(path: str, only_fmt: str | None) -> bool:
    """``cfg.only_fmt`` 过滤：None 全收，"raw" 只收 RAW，"jpg" 只收 .jpg/.jpeg。"""
    if not only_fmt:
        return True
    ext = os.path.splitext(path)[1].lower()
    if only_fmt == "raw":
        return ext in RAW_EXTS
    if only_fmt == "jpg":
        return ext in (".jpg", ".jpeg")
    return True


def scan_directory(src: str, cfg: Config) -> tuple[list[ImageRecord], list[str]]:
    """扫描源目录。

    返回 (records, skipped)：records 按拍摄时间/路径排序；skipped 是无法 stat 的路径。
    解码失败在这里不处理（分析阶段统一记为 error），扫描不打开图片，速度最快。
    """
    records: list[ImageRecord] = []
    skipped: list[str] = []

    if os.path.isfile(src):
        paths: Iterator[str] = iter([src])
        src_root = os.path.dirname(src) or "."
    elif os.path.isdir(src):
        paths = iter_image_files(
            src,
            recursive=cfg.recursive,
            include=cfg.include,
            exclude=cfg.exclude,
        )
        src_root = src
    else:
        raise FileNotFoundError(f"源路径不存在: {src}")

    for path in paths:
        if not _only_fmt_ok(path, getattr(cfg, "only_fmt", None)):
            continue
        try:
            st = os.stat(path)
        except OSError:
            skipped.append(path)
            continue
        rel = os.path.relpath(path, src_root)
        records.append(
            ImageRecord(
                path=path,
                rel=rel,
                name=os.path.basename(path),
                size=st.st_size,
                mtime=st.st_mtime,
            )
        )

    # RAW+JPG 配对（cfg.raw_pair，默认开）
    if getattr(cfg, "raw_pair", True):
        records, _absorbed = _pair_raw(records)

    # 排序：有拍摄时间的按时间，否则按路径，保证结果稳定可复现
    records.sort(key=lambda r: (r.time_ts if r.time_ts is not None else r.mtime, r.path.lower()))
    return records, skipped
