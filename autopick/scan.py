# -*- coding: utf-8 -*-
"""目录扫描：把源目录里的图片枚举成 ImageRecord（只做轻量 stat，不做解码）。"""
from __future__ import annotations

import os
from typing import Iterator

from .config import Config
from .models import ImageRecord
from .util import iter_image_files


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

    # 排序：有拍摄时间的按时间，否则按路径，保证结果稳定可复现
    records.sort(key=lambda r: (r.time_ts if r.time_ts is not None else r.mtime, r.path.lower()))
    return records, skipped
