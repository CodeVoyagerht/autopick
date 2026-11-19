#!/usr/bin/env python3
"""校验技能与预设：frontmatter 能解析、字段齐全、预设 YAML 能读。

    python tools/check_skill.py

DSH 的预设里有 ``!!js`` 这种自定义标签，PyYAML 默认不认，这里注册成「读到即忽略」。
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SKILL = ROOT / "agent" / "SKILL.md"
PRESET_DIR = ROOT / "agent" / "preset"
NAME = "autopick"


def _frontmatter(text: str) -> str:
    if not text.startswith("---"):
        raise SystemExit("SKILL.md 必须以 --- 开头的 frontmatter 起始")
    parts = text.split("---", 2)
    if len(parts) < 3:
        raise SystemExit("frontmatter 没有闭合的 ---")
    return parts[1]


def _yaml():
    try:
        import yaml  # type: ignore
    except ImportError:
        raise SystemExit("需要 pyyaml：python -m pip install pyyaml")
    return yaml


def main() -> int:
    yaml = _yaml()

    class Loader(yaml.SafeLoader):
        pass

    Loader.add_multi_constructor("tag:yaml.org,2002:js", lambda loader, suffix, node: None)
    Loader.add_multi_constructor("!", lambda loader, suffix, node: None)

    problems = []
    meta = yaml.safe_load(_frontmatter(SKILL.read_text(encoding="utf-8"))) or {}
    for key in ("name", "description", "license"):
        if not meta.get(key):
            problems.append(f"SKILL.md frontmatter 缺字段：{key}")
    if meta.get("name") and meta["name"] != NAME:
        problems.append(f"name 应为 {NAME}，实际 {meta['name']}")
    version = (meta.get("metadata") or {}).get("version")
    if not version:
        problems.append("缺 metadata.version")

    parsed = 0
    for path in sorted(PRESET_DIR.glob("*.yml")):
        try:
            data = yaml.load(path.read_text(encoding="utf-8"), Loader=Loader)
        except Exception as exc:  # noqa: BLE001 - 把解析错误原样报出来
            problems.append(f"{path.name} 解析失败：{exc}")
            continue
        if not data:
            problems.append(f"{path.name} 解析出来是空的")
            continue
        parsed += 1

    if problems:
        print("\n".join("✗ " + p for p in problems), file=sys.stderr)
        return 1
    print(f"[OK] {NAME} {version}；预设 {parsed} 份")
    return 0


if __name__ == "__main__":
    sys.exit(main())
