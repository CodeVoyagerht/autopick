# -*- coding: utf-8 -*-
"""挑图师一键入口。

两种用法：
- 双击 `挑图.bat`：弹出文件夹选择框，选完直接跑。
- 把文件夹拖到 `挑图.bat` 上：直接用这个文件夹。

跑完自动在浏览器里打开报告。想加参数（比如 `--top 20`）就在路径后面跟着写，
`挑图.bat "D:\\素材\\活动" --top 20`。

默认不复制图片，只出报告 —— 报告里能看分数、缩略图和原因；要精选图再去
网页版（`web.bat`）里点「导出选中」，或重新跑一次时显式去掉 `--no-copy`。
"""
from __future__ import annotations

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)


def _pick_folder() -> str | None:
    """弹出系统文件夹选择框；取消或环境不支持时返回 None。"""
    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception:
        return None
    try:
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        root.update()
        path = filedialog.askdirectory(title="选择要挑图的文件夹")
        root.destroy()
        return path or None
    except Exception:
        return None


def _split_args(argv: list[str]) -> tuple[str | None, list[str]]:
    """把参数分成「目标路径」和「其余选项」；拖多个只认第一个存在的目录。"""
    target = None
    extra: list[str] = []
    for item in argv:
        if item.startswith("-"):
            extra.append(item)
        elif target is None and os.path.exists(item):
            target = item
        else:
            extra.append(item)
    return target, extra


def _out_dir_for(target: str, extra: list[str]) -> str:
    """按 autopick 的默认规则推算输出目录，供跑完打开报告用。"""
    for i, item in enumerate(extra):
        if item in ("--out", "-o") and i + 1 < len(extra):
            return os.path.abspath(extra[i + 1])
        if item.startswith("--out="):
            return os.path.abspath(item.split("=", 1)[1])
    full = os.path.abspath(target)
    base = os.path.basename(full.rstrip("\\/")) or "autopick_out"
    return os.path.join(os.path.dirname(full), base + "_pick")


def main(argv: list[str]) -> int:
    if "--no-wait" in argv:
        argv = [a for a in argv if a != "--no-wait"]

    target, extra = _split_args(argv)
    if target is None:
        print("[挑图师] 请选择要挑图的文件夹…")
        target = _pick_folder()
        if not target:
            print("[跳过] 没有选择文件夹。")
            return 1
    if os.path.isfile(target):
        target = os.path.dirname(target)
    if not os.path.isdir(target):
        print(f"[错误] 不是文件夹：{target}")
        return 2

    out = _out_dir_for(target, extra)
    print(f"[挑图师] 目录：{target}")
    print(f"[挑图师] 结果会写到：{out}")
    print(f"[挑图师] 参数：{' '.join(extra) if extra else '（默认：不复制图片，只出报告）'}")
    print("-" * 64)

    cmd = [sys.executable, "-m", "autopick", target, *extra]
    rc = subprocess.call(cmd, cwd=PROJECT)
    print("-" * 64)

    if rc != 0:
        print(f"[失败] 退出码 {rc}。上面几行有具体原因。")
        return rc

    page = os.path.join(out, "report.html")
    if os.path.isfile(page):
        try:
            os.startfile(page)  # noqa: S606 - 故意的：打开本地报告
            print(f"[完成] 报告已打开：{page}")
        except OSError:
            print(f"[完成] 报告在这里：{page}")
    else:
        print(f"[完成] 没找到报告（可能用了 --no-html）：{page}")
    print("[提示] 想从报告里挑出精选图，双击 web.bat 打开网页版再点「导出选中」。")
    return 0


if __name__ == "__main__":
    code = main(sys.argv[1:])
    if "--no-wait" not in sys.argv[1:]:
        try:
            input("\n按回车键关闭窗口…")
        except EOFError:
            pass
    sys.exit(code)
