# -*- coding: utf-8 -*-
"""运行配置：默认权重、阈值、输出约定，以及 JSON 配置文件加载。"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from typing import Any

from .raw import RAW_EXTS

#: 默认扫描的图片扩展名。``Config.include`` 是**额外包含**，不会替换这个集合。
#: RAW（CR2/CR3/NEF/ARW/DNG/RAF…）默认也在内 —— 解码走内嵌 JPEG 预览。
IMAGE_EXTS = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif",
} | RAW_EXTS

# 模块权重（总和不必恰好为 1，scoring 会按实际可用项归一化）
DEFAULT_WEIGHTS: dict[str, float] = {
    "tech": 0.35,       # 技术质量：清晰度 / 曝光 / 分辨率 / 噪声
    "aesthetic": 0.25,  # 审美构图：三分法 / 主体显著性 / 色彩
    "content": 0.20,    # 内容质量：AI（有无人、主体、水印）
    "semantic": 0.20,   # 语义匹配：AI（与 --desc 的贴合度）
}

# 等级分数线（按 final_score 从高到低）
GRADE_THRESHOLDS: list[tuple[str, float]] = [
    ("S", 88.0), ("A", 78.0), ("B", 68.0), ("C", 58.0), ("D", 0.0),
]


@dataclass
class Config:
    # ---- 扫描 ----
    recursive: bool = True
    include: list[str] = field(default_factory=list)   # 额外匹配（在 IMAGE_EXTS 之上追加，不替换）
    exclude: list[str] = field(default_factory=list)   # 目录名/通配符排除
    raw_pair: bool = True          # 同目录同名的 RAW+JPG 合成一条（用 JPG 评分）
    only_fmt: str | None = None    # None=全部；"raw"=只扫 RAW；"jpg"=只扫 JPG/JPEG

    # ---- 分析 ----
    analyze_max_side: int = 1024   # 分析用缩略图长边（统一尺度，保证分数可比）
    jobs: int = 0                  # 0=自动（min(cpu, 8)）
    executor: str = "process"      # process / thread
    cache: bool = True             # 复用上次分析结果（按 path+mtime+size）
    cache_dir: str = ".autopick-cache"

    # ---- 去重 ----
    dhash_size: int = 8            # 8 => 64bit hash
    hamming_threshold: int = 8     # <= 视为相似
    dedupe_time_window: float = 2.0   # 秒；拍摄时间在此窗口内才允许并入同组
    dedupe_require_time: bool = False  # True=时间窗是硬条件；False=仅作加分
    # 去重严格程度：conservative=只并几乎相同的；balanced=默认；aggressive=连曝光/白平衡变体一起并
    dedupe_mode: str = "balanced"

    # ---- 审美 ----
    saliency_grid: int = 16        # saliency 降采样网格

    # ---- 评分 / 筛选 ----
    weights: dict[str, float] = field(default_factory=dict)  # 空 => DEFAULT_WEIGHTS
    min_score: float = 60.0        # 选中门槛
    top: int | None = None         # 只选前 N 张（仍受 min_score 约束，--no-min 可放开）
    keep_pct: float = 0.0          # >0 时只保留分数最高的这一比例（0=不限）
    auto_threshold: bool = False   # True 时自动找分数断崖，只留断崖之上
    enforce_min_score: bool = True

    # ---- AI（可选增强；不可用则自动降级为离线模式） ----
    ai_provider: str = "auto"      # auto / off / mock / openai / gemini / ollama
    ai_model: str | None = None
    ai_base_url: str | None = None  # 兼容 OpenAI 的自定义端点
    ai_timeout: float = 60.0
    ai_concurrency: int = 4
    ai_api_key: str | None = None   # 也可用环境变量 OPENAI_API_KEY / GEMINI_API_KEY
    desc: str | None = None         # 目标描述（语义匹配依据）
    ai_max_images: int = 0          # 0=全部；>0 只对预筛后的前 N 张做 AI（省钱）

    # ---- 输出 ----
    out: str = "autopick_out"
    copy_selected: bool = True      # 是否复制精选图到 selected/
    copy_mode: str = "copy"         # copy / move / link
    copy_raw: bool = False          # 精选图有配对 RAW 时，把 RAW 原件也复制一份
    write_html: bool = True
    write_json: bool = True
    write_csv: bool = True
    thumb_side: int = 360           # 报告缩略图长边
    keep_structure: bool = True     # 精选输出保留源目录结构

    def resolved_weights(self) -> dict[str, float]:
        return dict(self.weights) if self.weights else dict(DEFAULT_WEIGHTS)

    def resolved_jobs(self) -> int:
        if self.jobs > 0:
            return self.jobs
        return max(1, min(os.cpu_count() or 4, 8))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_EXECUTORS = ("process", "thread")
_COPY_MODES = ("copy", "move", "link")
_WEIGHT_KEYS = ("tech", "aesthetic", "content", "semantic")
DEDUPE_MODES = ("conservative", "balanced", "aggressive")


def _validate(cfg: Config) -> None:
    """校验配置值。坏值在扫描之前就报错，并指明是哪个字段。

    CLI 参数由 argparse 把关（choices / _positive_int 等），但 JSON 配置文件是
    直接 ``setattr`` 的。不校验的话，``{"jobs": "many"}`` 会等到扫描后才在
    ``config.py:79`` 抛 ``TypeError: '>' not supported...``，``{"copy_mode":
    "hardlink"}`` 更是全部分析完才抛 ``ValueError`` —— 用户/agent 很难定位。

    规则与 CLI 保持一致：``top`` 必须是 >=1 的整数或 null（CLI 的 ``--top 0``
    也会报错），``thumb_side`` 太小会被缩略图逻辑静默钳到 16，这里直接拒绝。
    """
    def bad(msg: str) -> "ValueError":
        return ValueError(f"配置无效：{msg}")

    if not isinstance(cfg.jobs, int) or isinstance(cfg.jobs, bool):
        raise bad(f"jobs 需要整数，收到 {cfg.jobs!r}")
    if cfg.executor not in _EXECUTORS:
        raise bad(f"executor 只能是 {' / '.join(_EXECUTORS)}，收到 {cfg.executor!r}")
    if cfg.copy_mode not in _COPY_MODES:
        raise bad(f"copy_mode 只能是 {' / '.join(_COPY_MODES)}，收到 {cfg.copy_mode!r}")
    if not isinstance(cfg.thumb_side, int) or cfg.thumb_side < 16:
        raise bad(f"thumb_side 需要 >=16 的整数，收到 {cfg.thumb_side!r}")
    if cfg.top is not None and (not isinstance(cfg.top, int) or cfg.top < 1):
        raise bad(f"top 需要 >=1 的整数或 null，收到 {cfg.top!r}")
    if not isinstance(cfg.keep_pct, (int, float)) or not (0 <= cfg.keep_pct <= 100):
        raise bad(f"keep_pct 需要 0-100 的数值（0 表示不限），收到 {cfg.keep_pct!r}")
    if cfg.only_fmt not in (None, "raw", "jpg"):
        raise bad(f"only_fmt 只能是 null / 'raw' / 'jpg'，收到 {cfg.only_fmt!r}")
    if not isinstance(cfg.min_score, (int, float)) or not (0 <= cfg.min_score <= 100):
        raise bad(f"min_score 需要 0-100，收到 {cfg.min_score!r}")
    if not isinstance(cfg.analyze_max_side, int) or cfg.analyze_max_side < 64:
        raise bad(f"analyze_max_side 需要 >=64 的整数，收到 {cfg.analyze_max_side!r}")
    if not isinstance(cfg.saliency_grid, int) or cfg.saliency_grid < 4:
        raise bad(f"saliency_grid 需要 >=4 的整数，收到 {cfg.saliency_grid!r}")
    if not isinstance(cfg.dhash_size, int) or cfg.dhash_size < 4:
        raise bad(f"dhash_size 需要 >=4 的整数，收到 {cfg.dhash_size!r}")
    if not isinstance(cfg.hamming_threshold, int) or cfg.hamming_threshold < 0:
        raise bad(f"hamming_threshold 需要 >=0 的整数，收到 {cfg.hamming_threshold!r}")
    if not isinstance(cfg.dedupe_time_window, (int, float)) or cfg.dedupe_time_window < 0:
        raise bad(f"dedupe_time_window 需要 >=0，收到 {cfg.dedupe_time_window!r}")
    if cfg.dedupe_mode not in DEDUPE_MODES:
        raise bad(
            f"dedupe_mode 只能是 {' / '.join(DEDUPE_MODES)}，收到 {cfg.dedupe_mode!r}"
        )
    if not isinstance(cfg.ai_max_images, int) or cfg.ai_max_images < 0:
        raise bad(f"ai_max_images 需要 >=0 的整数（0=全部），收到 {cfg.ai_max_images!r}")
    if not isinstance(cfg.ai_concurrency, int) or cfg.ai_concurrency < 1:
        raise bad(f"ai_concurrency 需要 >=1 的整数，收到 {cfg.ai_concurrency!r}")
    if not isinstance(cfg.ai_timeout, (int, float)) or cfg.ai_timeout <= 0:
        raise bad(f"ai_timeout 需要 >0，收到 {cfg.ai_timeout!r}")
    if not isinstance(cfg.weights, dict):
        raise bad(f"weights 需要对象，收到 {type(cfg.weights).__name__}")
    if cfg.weights:
        unknown = [k for k in cfg.weights if k not in _WEIGHT_KEYS]
        if unknown:
            raise bad(f"weights 里有未知维度 {unknown}，只能是 {list(_WEIGHT_KEYS)}")
        for k, v in cfg.weights.items():
            if not isinstance(v, (int, float)) or isinstance(v, bool) or v < 0:
                raise bad(f"weights.{k} 需要 >=0 的数值，收到 {v!r}")
        if sum(float(v) for v in cfg.weights.values()) <= 0:
            raise bad("weights 总和必须 > 0（全零会让评分退回算术平均）")


def load_config(path: str | None) -> Config:
    """从 JSON 文件加载配置（未知键忽略，便于向前兼容）。

    用 ``utf-8-sig`` 读：Windows 记事本 / PowerShell ``Set-Content -Encoding UTF8``
    存出来的 JSON 带 BOM，按 ``utf-8`` 读会直接抛
    ``Unexpected UTF-8 BOM``。无 BOM 的文件用 utf-8-sig 也能正常读。

    加载后立即 ``_validate``：坏值在扫描前就报错，不留到分析中途。
    """
    cfg = Config()
    if not path:
        return cfg
    if not os.path.isfile(path):
        raise FileNotFoundError(f"配置文件不存在: {path}")
    with open(path, "r", encoding="utf-8-sig") as f:
        data = json.load(f)
    known = {f for f in Config.__dataclass_fields__}
    for k, v in data.items():
        if k in known:
            setattr(cfg, k, v)
    _validate(cfg)
    return cfg
