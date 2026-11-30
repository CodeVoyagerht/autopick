# -*- coding: utf-8 -*-
"""RAW 支持：从相机 RAW 文件里提取内嵌的 JPEG 预览图。

本机没有 rawpy / exiftool，也不想为了挑图装一个几百 MB 的依赖，所以走
「读内嵌预览」这条路：绝大多数相机 RAW（CR2/CR3/NEF/ARW/DNG/RAF/ORF/RW2…）
都在文件里内嵌了一张或多张 JPEG —— 相机缩略图（160×120）加一张全尺寸预览。

做法是扫全文件的 JPEG 起始标记 ``FF D8 FF``，从每个起点按段长走到 ``FF D9``
切出一段完整 JPEG，再用 PIL 只读文件头拿尺寸，取像素最多的那张（跳过相机
缩略图）。不需要理解 TIFF/IFD 结构，对各家 RAW 都通用。

限制：预览图通常是相机生成的 8-bit JPEG（可能带机内风格/降噪），和真实 RAW
的宽容度不同 —— 挑图看的是构图/清晰度/曝光趋势，够用；但曝光极端（大光比）
时预览可能已经过曝或死黑，判定会比 RAW 本体严一点。
"""
from __future__ import annotations

import io
import mmap
import os

from PIL import Image

# 各家相机 RAW 扩展名（统一小写）
RAW_EXTS = {
    ".cr2", ".cr3", ".crw",          # Canon
    ".nef", ".nrw",                  # Nikon
    ".arw", ".srf", ".sr2",          # Sony
    ".dng",                          # Adobe / 通用
    ".raf",                          # Fujifilm
    ".orf",                          # Olympus
    ".rw2",                          # Panasonic
    ".pef",                          # Pentax
    ".srw",                          # Samsung
    ".3fr", ".fff",                  # Hasselblad
    ".mrw",                          # Minolta
    ".x3f",                          # Sigma
    ".r3d",                          # RED
    ".iiq",                          # Phase One
}

# 给报告/统计用的显示名
RAW_LABELS = {
    ".cr2": "CR2", ".cr3": "CR3", ".crw": "CRW",
    ".nef": "NEF", ".nrw": "NRW",
    ".arw": "ARW", ".srf": "SRF", ".sr2": "SR2",
    ".dng": "DNG", ".raf": "RAF", ".orf": "ORF", ".rw2": "RW2",
    ".pef": "PEF", ".srw": "SRW", ".3fr": "3FR", ".fff": "FFF",
    ".mrw": "MRW", ".x3f": "X3F", ".r3d": "R3D", ".iiq": "IIQ",
}

_SOI = b"\xff\xd8\xff"
_MIN_JPEG_BYTES = 4096   # 比这还小的多半是相机缩略图或元数据块，不要


def is_raw(path_or_name: str) -> bool:
    """按扩展名判断是不是 RAW。"""
    return os.path.splitext(path_or_name)[1].lower() in RAW_EXTS


def raw_label(path_or_name: str) -> str:
    """RAW 扩展名 -> 报告里的短标签；不是 RAW 时返回空串。"""
    ext = os.path.splitext(path_or_name)[1].lower()
    if ext not in RAW_EXTS:
        return ""
    return RAW_LABELS.get(ext, ext.lstrip(".").upper())


def _jpeg_span(buf: mmap.mmap | bytes, start: int) -> bytes | None:
    """从 ``start`` 处的 SOI 开始，走到 EOI，返回完整 JPEG 字节。

    注意 SOS（FFDA）之后是熵编码数据流、没有段结构，必须改成搜 EOI 标记
    （压缩数据里 0xFF 只会以 0xFF00 填充或 RST/EOI 标记出现，所以直接搜
    ``FF D9`` 是安全的）。
    """
    size = len(buf)
    pos = start + 2
    while pos + 1 < size:
        if buf[pos] != 0xFF:
            return None
        marker = buf[pos + 1]
        if marker == 0xD9:                       # EOI
            return bytes(buf[start:pos + 2])
        if marker == 0xDA:                       # SOS：后面是压缩数据
            eoi = buf.find(b"\xff\xd9", pos + 2)
            if eoi == -1:
                return None
            return bytes(buf[start:eoi + 2])
        if marker == 0x00 or marker == 0x01 or 0xD0 <= marker <= 0xD7:
            pos += 2                             # 无长度字段的标记
            continue
        if pos + 4 > size:
            return None
        seg_len = int.from_bytes(buf[pos + 2:pos + 4], "big")
        if seg_len < 2:
            return None
        pos += 2 + seg_len
    return None


def extract_preview(path: str, min_side: int = 480) -> bytes | None:
    """提取 RAW 里最大的一张内嵌 JPEG 预览。

    参数
    ----
    path: RAW 文件路径
    min_side: 预览图短边下限；相机缩略图（通常 160）会被过滤掉

    返回
    ----
    完整 JPEG 字节；找不到合格预览时返回 None。
    """
    try:
        fh = open(path, "rb")
    except OSError:
        return None
    with fh:
        try:
            buf = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        except (OSError, ValueError):
            # 0 字节文件 / 特殊设备文件：mmap 失败就退回整体读（小文件无妨）
            fh.seek(0)
            buf = fh.read()
        try:
            best: bytes | None = None
            best_pixels = 0
            idx = buf.find(_SOI)
            while idx != -1:
                blob = _jpeg_span(buf, idx)
                if blob is not None and len(blob) >= _MIN_JPEG_BYTES:
                    try:
                        with Image.open(io.BytesIO(blob)) as im:
                            w, h = im.size
                            if min(w, h) >= min_side and w * h > best_pixels:
                                best_pixels = w * h
                                best = blob
                    except Exception:
                        pass
                idx = buf.find(_SOI, idx + 3)
            return best
        finally:
            if isinstance(buf, mmap.mmap):
                buf.close()
