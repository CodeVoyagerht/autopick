# -*- coding: utf-8 -*-
"""数据模型：整个工具在各模块之间传递的记录结构。

所有模块只依赖这里的字段约定（见 docs/CONTRACT.md），不要另建平行结构。
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass
class ImageRecord:
    """一张图片的全部信息与分析结果。"""

    # ---- 扫描阶段（scan.py 填充） ----
    path: str                      # 绝对路径
    rel: str = ""                  # 相对源目录的路径
    name: str = ""                 # 文件名
    size: int = 0                  # 字节数
    mtime: float = 0.0             # 文件修改时间（epoch 秒）
    width: int = 0                 # 视觉宽（EXIF 转正后）
    height: int = 0                # 视觉高（EXIF 转正后）
    fmt: str = ""                  # 'JPEG' / 'PNG' / 'RAW:CR3' ...
    time_ts: float | None = None   # 拍摄时间 epoch（EXIF DateTimeOriginal 优先，否则 mtime）
    exif_date: str | None = None   # 'YYYY:MM:DD HH:MM:SS' 原样，便于展示
    error: str | None = None       # 读取失败时的原因；不为 None 表示坏图
    # 同一次拍摄的 RAW 原件（RAW+JPG 双存时配对；评分用 JPG，出片用 RAW）
    raw_path: str | None = None

    # ---- 分析阶段（各 analyzer 填充） ----
    tech: dict[str, Any] | None = None       # quality.analyze() 结果
    aesthetic: dict[str, Any] | None = None  # aesthetic.analyze() 结果
    ai: dict[str, Any] | None = None         # ai.analyze_records() 结果
    phash: str | None = None                 # 感知哈希（dedupe 填）
    # 16x16 灰度指纹（0-255，行优先展平，长度 256）；用于去重的二次校验，
    # 解决纯色/低细节图 dHash 全 0 导致的误判。由 cli 分析阶段填充。
    fingerprint: list[float] | None = None
    # 全图 R/G、B/G 通道均值比（灰世界色偏）。去重时用来识别「连拍组里
    # 白平衡明显跑偏的那一张」，避免组内择优选出偏色图。由 cli 分析阶段填充。
    color_ratio: tuple[float, float] | None = None

    # ---- 评分与结论（scoring.py 填充） ----
    scores: dict[str, float] = field(default_factory=dict)  # {'tech':..,'aesthetic':..,'content':..,'semantic':..}
    final_score: float = 0.0
    grade: str = ""                # S/A/B/C/D
    rank: int = 0                  # 1 起
    verdict: str = "candidate"     # candidate / selected / rejected / duplicate / error
    reasons: list[str] = field(default_factory=list)
    duplicate_of: str | None = None   # 被判重复时，指向同组最优图的 path
    group_id: str | None = None       # 去重分组 id

    # ---- 便捷方法 ----
    @property
    def ok(self) -> bool:
        return self.error is None

    @property
    def pixels(self) -> int:
        return self.width * self.height

    def to_dict(self) -> dict[str, Any]:
        """序列化为 dict。

        ``pixels`` 是 property，``asdict`` 不会带出来；但 CSV 报告里有这一列，
        JSON 缺了会让两份报告对不上，所以显式补上。
        """
        d = asdict(self)
        d["pixels"] = self.pixels
        return d


@dataclass
class AiResult:
    """AI 层返回的单图结果（序列化后存进 ImageRecord.ai）。"""

    ok: bool = False
    content_score: float | None = None   # 0-100 内容质量（主体清楚、无遮挡/水印）
    semantic_score: float | None = None  # 0-100 与目标描述匹配度
    has_person: bool | None = None
    person_count: int | None = None
    watermark: bool | None = None
    scene: str | None = None             # 场景标签，如 '户外/草地'
    tags: list[str] = field(default_factory=list)
    reason: str = ""                     # 一句话理由
    error: str | None = None
    provider: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def record_from_dict(d: dict[str, Any]) -> ImageRecord:
    """从缓存 / JSON 恢复（容忍未知字段，便于版本升级）。"""
    known = {f for f in ImageRecord.__dataclass_fields__}
    return ImageRecord(**{k: v for k, v in d.items() if k in known})
