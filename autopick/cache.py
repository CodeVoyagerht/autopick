# -*- coding: utf-8 -*-
"""分析结果缓存：避免每次重跑都对同一批图重新解码分析。

缓存 key = 文件 path + mtime + size + 配置指纹。文件被修改/配置变化会自动失效。
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Any

from .config import Config
from .models import ImageRecord


class AnalysisCache:
    VERSION = 3

    def __init__(self, cache_dir: str, enabled: bool = True):
        self.dir = cache_dir
        self.enabled = enabled
        self.data: dict[str, dict[str, Any]] = {}
        self._dirty = False
        self._path = os.path.join(cache_dir, "analysis.json")

    # ---- 生命周期 ----
    def load(self) -> "AnalysisCache":
        if not self.enabled:
            return self
        try:
            with open(self._path, "r", encoding="utf-8") as f:
                blob = json.load(f)
            if blob.get("version") == self.VERSION and isinstance(blob.get("entries"), dict):
                self.data = blob["entries"]
        except (OSError, ValueError, AttributeError):
            self.data = {}
        return self

    def save(self) -> None:
        if not self.enabled or not self._dirty:
            return
        try:
            os.makedirs(self.dir, exist_ok=True)
            tmp = self._path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"version": self.VERSION, "entries": self.data}, f, ensure_ascii=False)
            os.replace(tmp, self._path)
            self._dirty = False
        except OSError:
            pass  # 缓存写失败不影响主流程

    # ---- 读写 ----
    @staticmethod
    def fingerprint(cfg: Config) -> str:
        """影响分析结果的配置指纹。

        必须把**所有**会改变 analyze 输出的参数拼进来：analyze_max_side、
        saliency_grid、dhash_size。漏掉 dhash_size 时，8 位和 16 位哈希会共用
        缓存（phash 长度从 16 hex 变 64 hex），去重阈值行为跟着变。
        """
        raw = (
            f"v{AnalysisCache.VERSION}"
            f"|max={cfg.analyze_max_side}"
            f"|sal={cfg.saliency_grid}"
            f"|dh={cfg.dhash_size}"
        )
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]

    def key(self, rec: ImageRecord, cfg: Config) -> str:
        raw = f"{rec.path}|{rec.mtime:.3f}|{rec.size}|{self.fingerprint(cfg)}"
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()

    def get(self, rec: ImageRecord, cfg: Config) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        return self.data.get(self.key(rec, cfg))

    def put(self, rec: ImageRecord, cfg: Config, payload: dict[str, Any]) -> None:
        if not self.enabled:
            return
        self.data[self.key(rec, cfg)] = payload
        self._dirty = True

    def prune(self, keep_keys: set[str]) -> None:
        """丢弃本次未出现的条目，防止缓存膨胀。

        注意：key 里不含「源目录」，多个源目录共用同一个 out 目录时，调用它会让
        两边互相清空对方的缓存（下一轮全部重新分析）。CLI 默认**不调用**它，
        只在条目数超过上限时才清理（见 ``maybe_trim``）。
        """
        if not self.enabled or not self.data:
            return
        stale = [k for k in self.data if k not in keep_keys]
        for k in stale:
            self.data.pop(k, None)
        if stale:
            self._dirty = True

    def maybe_trim(self, limit: int = 200_000) -> None:
        """缓存条目超过上限时整体丢弃（宁可重算，也不要无限膨胀）。"""
        if not self.enabled or len(self.data) <= limit:
            return
        self.data.clear()
        self._dirty = True
