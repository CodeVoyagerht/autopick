# -*- coding: utf-8 -*-
"""测试运行器（不依赖 pytest）。

用法：
    python tests/run_tests.py            # 跑全部
    python tests/run_tests.py quality    # 只跑 test_quality.py
"""
from __future__ import annotations

import importlib
import os
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTS = os.path.join(ROOT, "tests")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if TESTS not in sys.path:
    sys.path.insert(0, TESTS)


def discover(filter_name: str | None = None):
    """产出 (module_file, func_name, callable)。"""
    files = sorted(
        f for f in os.listdir(TESTS)
        if f.startswith("test_") and f.endswith(".py")
    )
    if filter_name:
        files = [f for f in files if filter_name in f]
    for fname in files:
        modname = fname[:-3]
        mod = importlib.import_module(modname)
        for name in dir(mod):
            if name.startswith("test_") and callable(getattr(mod, name)):
                yield fname, name, getattr(mod, name)


def main(argv: list[str]) -> int:
    filter_name = argv[0] if argv else None
    t0 = time.perf_counter()
    passed, failed, failures = 0, 0, []
    for fname, name, fn in discover(filter_name):
        try:
            fn()
            passed += 1
            print(f"  PASS  {fname}::{name}")
        except Exception as e:  # noqa: BLE001 - 测试运行器要兜住所有异常
            failed += 1
            failures.append((fname, name, e, traceback.format_exc()))
            print(f"  FAIL  {fname}::{name}: {e}")
    elapsed = time.perf_counter() - t0
    print(f"\n{'=' * 60}\n通过 {passed} / 失败 {failed}，耗时 {elapsed:.2f}s")
    if failures:
        print("\n失败详情：")
        for fname, name, e, tb in failures:
            print(f"\n--- {fname}::{name} ---\n{tb}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
