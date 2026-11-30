# -*- coding: utf-8 -*-
"""命令行入口与流程编排。

整体流水线：
    扫描目录 -> 并行分析（技术质量 / 审美构图 / 感知哈希，带缓存）
    -> AI 可选增强（内容 / 语义） -> 加权评分 -> 相似图去重 -> 筛选
    -> 复制精选图 + 输出 CSV/JSON/HTML 报告
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import shutil
import sys
import tempfile
import time
from typing import Any

import numpy as np
from PIL import Image

from . import __version__, aesthetic, ai, dedupe, quality, report
from .cache import AnalysisCache
from .config import Config, _WEIGHT_KEYS, load_config
from .models import ImageRecord
from .scan import scan_directory
from .scoring import apply_selection, score_record, summarize
from .util import ensure_dir, fmt_duration, load_image, log, setup_logging

FINGERPRINT_GRID = 16  # 16x16 灰度指纹，去重时做二次校验


def _color_ratio(img: Image.Image) -> tuple[float, float] | None:
    """全图 R/G、B/G 通道均值比（灰世界色偏）。

    去重时用它在「连拍组」里识别白平衡明显跑偏的那张——单张图不判断，
    因为没法分清「白平衡错」和「场景本来就暖」。
    """
    try:
        arr = np.asarray(img.convert("RGB"), dtype=np.float32)
        mean = arr.reshape(-1, 3).mean(axis=0) + 1e-6
        return (float(mean[0] / mean[1]), float(mean[2] / mean[1]))
    except Exception:  # noqa: BLE001 - 辅助字段，失败不影响主流程
        return None


def _fingerprint(img) -> list[float]:
    """生成 16x16 灰度指纹（0-255，行优先），用于区分 dHash 无法区分的纯色/平涂图。"""
    small = img.convert("L").resize((FINGERPRINT_GRID, FINGERPRINT_GRID), Image.BILINEAR)
    arr = np.asarray(small, dtype=np.float32).ravel()
    return [round(float(v), 1) for v in arr]


# --------------------------------------------------------------------------- #
# 单图分析（模块级函数，供 ProcessPoolExecutor pickle）
# --------------------------------------------------------------------------- #
def analyze_one(path: str, cfg: Config) -> dict[str, Any]:
    """分析单张图片，返回可序列化结果。任何失败都记录在 error/xxx_error 字段。"""
    result: dict[str, Any] = {"path": path, "error": None}
    try:
        loaded = load_image(path, cfg.analyze_max_side)
    except Exception as e:  # noqa: BLE001 - 坏图不能阻断整批
        result["error"] = f"解码失败: {type(e).__name__}: {e}"
        return result

    result["meta"] = {
        "width": loaded.width,
        "height": loaded.height,
        "fmt": loaded.fmt,
        "time_ts": loaded.time_ts,
        "exif_date": loaded.exif_date,
    }
    rec = ImageRecord(
        path=path,
        width=loaded.width,
        height=loaded.height,
        fmt=loaded.fmt,
        time_ts=loaded.time_ts,
    )
    try:
        result["tech"] = quality.analyze(rec, loaded.image, cfg)
    except Exception as e:  # noqa: BLE001
        result["tech_error"] = f"技术质量分析失败: {type(e).__name__}: {e}"
    try:
        result["aesthetic"] = aesthetic.analyze(rec, loaded.image, cfg)
    except Exception as e:  # noqa: BLE001
        result["aesthetic_error"] = f"审美分析失败: {type(e).__name__}: {e}"
    try:
        result["phash"] = dedupe.compute_hash(loaded.image, cfg.dhash_size)
    except Exception as e:  # noqa: BLE001
        result["hash_error"] = f"哈希计算失败: {type(e).__name__}: {e}"
    try:
        result["fingerprint"] = _fingerprint(loaded.image)
    except Exception as e:  # noqa: BLE001
        result["fingerprint"] = None
        result["fingerprint_error"] = f"指纹计算失败: {type(e).__name__}: {e}"
    result["color_ratio"] = _color_ratio(loaded.image)
    return result


def _apply_result(rec: ImageRecord, res: dict[str, Any]) -> None:
    """把分析结果回填到记录上。"""
    if res.get("error"):
        rec.error = res["error"]
        rec.verdict = "error"
        return
    meta = res.get("meta") or {}
    rec.width = int(meta.get("width") or rec.width or 0)
    rec.height = int(meta.get("height") or rec.height or 0)
    rec.fmt = meta.get("fmt") or rec.fmt
    if meta.get("time_ts"):
        rec.time_ts = float(meta["time_ts"])
    rec.exif_date = meta.get("exif_date") or rec.exif_date
    if res.get("tech_error") or res.get("aesthetic_error"):
        rec.reasons.append(res.get("tech_error") or res.get("aesthetic_error"))
    rec.tech = res.get("tech")
    rec.aesthetic = res.get("aesthetic")
    rec.phash = res.get("phash")
    rec.fingerprint = res.get("fingerprint")
    rec.color_ratio = res.get("color_ratio")


# --------------------------------------------------------------------------- #
# 并行分析
# --------------------------------------------------------------------------- #
def _pool_map(pool_cls, pending: list[ImageRecord], cfg: Config, jobs: int) -> dict[str, dict]:
    results: dict[str, dict] = {}
    with pool_cls(max_workers=jobs) as ex:
        futures = {ex.submit(analyze_one, rec.path, cfg): rec for rec in pending}
        total = len(futures)
        for i, fut in enumerate(cf.as_completed(futures), 1):
            rec = futures[fut]
            try:
                results[rec.path] = fut.result()
            except Exception as e:  # noqa: BLE001 - worker 崩溃
                results[rec.path] = {"path": rec.path, "error": f"分析进程异常: {type(e).__name__}: {e}"}
            if i % 20 == 0 or i == total:
                log.info("分析进度 %d/%d", i, total)
    return results


def _analyze_all(records: list[ImageRecord], cfg: Config) -> None:
    cache = AnalysisCache(os.path.join(cfg.out, cfg.cache_dir), enabled=cfg.cache).load()
    pending: list[ImageRecord] = []
    cached_n = 0
    for rec in records:
        hit = cache.get(rec, cfg)
        if hit is not None:
            _apply_result(rec, hit)
            cached_n += 1
        else:
            pending.append(rec)
    if cached_n:
        log.info("缓存命中 %d 张，需要分析 %d 张", cached_n, len(pending))
    if not pending:
        cache.save()
        return

    jobs = cfg.resolved_jobs()
    if jobs <= 1 or len(pending) <= 2:
        results = {}
        for i, rec in enumerate(pending, 1):
            results[rec.path] = analyze_one(rec.path, cfg)
            if i % 20 == 0 or i == len(pending):
                log.info("分析进度 %d/%d", i, len(pending))
    elif cfg.executor == "thread":
        results = _pool_map(cf.ThreadPoolExecutor, pending, cfg, jobs)
    else:
        try:
            results = _pool_map(cf.ProcessPoolExecutor, pending, cfg, jobs)
        except Exception as e:  # noqa: BLE001 - 进程池在受限环境可能不可用
            log.warning("进程池不可用（%s: %s），改用线程池", type(e).__name__, e)
            results = _pool_map(cf.ThreadPoolExecutor, pending, cfg, jobs)

    for rec in pending:
        res = results.get(rec.path, {"path": rec.path, "error": "分析无结果"})
        _apply_result(rec, res)
        if not res.get("error"):
            cache.put(rec, cfg, res)
    # 不做 prune：多个源目录共用同一个 out 时，prune 会互相清空对方的缓存，
    # 每次换目录都要重新分析（见 AnalysisCache.prune 的说明）。只用上限兜底。
    cache.maybe_trim()
    cache.save()


# --------------------------------------------------------------------------- #
# AI 可选阶段
# --------------------------------------------------------------------------- #
def _run_ai(records: list[ImageRecord], cfg: Config) -> str | None:
    if cfg.ai_provider == "off":
        log.info("AI 分析已关闭（--ai off），内容/语义维度跳过")
        return None
    try:
        provider = ai.provider_available(cfg)
    except Exception as e:  # noqa: BLE001
        log.warning("AI 可用性探测失败：%s", e)
        return None
    if not provider:
        log.warning(
            "未检测到可用视觉 AI（未设置 OPENAI_API_KEY/GEMINI_API_KEY，ollama 未运行），"
            "内容/语义维度跳过；最终分按离线三项权重归一化"
        )
        return None

    candidates = [r for r in records if r.ok]
    if cfg.ai_max_images > 0 and len(candidates) > cfg.ai_max_images:
        for rec in candidates:
            score_record(rec, cfg)  # 先用离线分数预排序，控制 AI 调用量
        candidates = sorted(candidates, key=lambda r: (-r.final_score, r.path))[: cfg.ai_max_images]
        log.info("AI 预筛：只分析离线分数最高的 %d 张", len(candidates))

    log.info("AI 分析：provider=%s，共 %d 张", provider, len(candidates))

    def progress(done: int, total: int) -> None:
        if done == total or done % 10 == 0:
            log.info("AI 进度 %d/%d", done, total)

    try:
        ai.analyze_records(candidates, cfg, progress=progress)
    except Exception as e:  # noqa: BLE001 - AI 失败不影响主流程
        log.warning("AI 分析失败，已降级为离线模式：%s: %s", type(e).__name__, e)
        return None
    return provider


# --------------------------------------------------------------------------- #
# 输出
# --------------------------------------------------------------------------- #
def _public_cfg(cfg: Config) -> dict[str, Any]:
    d = cfg.to_dict()
    d.pop("ai_api_key", None)  # 绝不把密钥写进报告
    return d


def _clean_stale_output(records: list[ImageRecord], cfg: Config) -> None:
    """清掉上一次运行留下的、本次已不再有效的产物。

    不清的话，同一个 out 目录先 ``--top 5`` 再 ``--top 2``，``selected\\`` 里
    还留着 5 个文件，summary 却说 2 张 —— 用户会把旧图当成本次结果。

    只删本工具会产出的路径：
      - ``thumbs\\`` 整个目录（缩略图是报告派生物，每次重新生成）；
      - ``selected\\`` 里与本次记录匹配、但本次不是 selected 的文件。
    ``--copy-mode move`` 例外：旧 selected 里的文件是之前「搬」过来的（源图已
    不存在），删掉就真丢图，因此 move 模式不清理 selected，只清 thumbs。
    """
    thumb_dir = os.path.join(cfg.out, "thumbs")
    if os.path.isdir(thumb_dir):
        try:
            shutil.rmtree(thumb_dir)
        except OSError as e:  # noqa: BLE001
            log.warning("清理旧缩略图失败：%s", e)

    if not cfg.copy_selected or cfg.copy_mode == "move":
        return
    sel_root = os.path.join(cfg.out, "selected")
    if not os.path.isdir(sel_root):
        return
    # 只处理「本次扫描到的图」对应的目标路径：不动用户自己放进 selected\ 的其他文件。
    known: set[str] = set()
    keep: set[str] = set()
    for rec in records:
        rel = rec.rel if cfg.keep_structure else rec.name
        full = os.path.normcase(os.path.join(sel_root, rel))
        known.add(full)
        if rec.verdict == "selected":
            keep.add(full)
    stale = 0
    for full in known - keep:
        try:
            os.remove(full)
            stale += 1
        except OSError:
            pass
    if stale:
        log.info("已清理 selected\\ 里 %d 个上次留下的旧文件", stale)


def _copy_selected(records: list[ImageRecord], cfg: Config) -> int:
    selected = [r for r in records if r.verdict == "selected"]
    if not selected or not cfg.copy_selected:
        return 0
    if cfg.copy_mode not in ("copy", "move", "link"):
        raise ValueError(f"未知 copy_mode: {cfg.copy_mode}")
    if cfg.copy_mode == "link":
        log.warning(
            "--copy-mode link 使用硬链接：selected\\ 里的精选图与源照片是同一个文件，"
            "编辑/覆盖精选图会直接改动源照片。只想留副本请用默认的 copy。"
        )
    dest_root = os.path.join(cfg.out, "selected")
    used: set[str] = set()
    count = 0
    failed = 0
    raw_copied = 0
    for rec in selected:
        rel = rec.rel if cfg.keep_structure else rec.name
        dest = os.path.join(dest_root, rel)
        base, ext = os.path.splitext(dest)
        i = 1
        while dest.lower() in used:
            dest = f"{base}_{i}{ext}"
            i += 1
        used.add(dest.lower())
        try:
            ensure_dir(os.path.dirname(dest) or dest_root)
            if cfg.copy_mode == "move":
                shutil.move(rec.path, dest)
            elif cfg.copy_mode == "link":
                try:
                    os.link(rec.path, dest)
                except OSError:
                    shutil.copy2(rec.path, dest)
            else:
                shutil.copy2(rec.path, dest)
            count += 1
        except OSError as e:
            # 单张失败（文件被占用、长路径、目标被占位成目录…）不能中断整批复制
            failed += 1
            log.warning("复制失败（已跳过）：%s -> %s：%s", rec.rel or rec.name, dest, e)
            continue
        # RAW+JPG 配对：用户要出片时把 RAW 原件一起带出来（同名，扩展名不同）
        if cfg.copy_raw and rec.raw_path:
            raw_dest = os.path.splitext(dest)[0] + os.path.splitext(rec.raw_path)[1]
            try:
                ensure_dir(os.path.dirname(raw_dest) or dest_root)
                shutil.copy2(rec.raw_path, raw_dest)
                raw_copied += 1
            except OSError as e:
                log.warning("RAW 复制失败（已跳过）：%s -> %s：%s", rec.raw_path, raw_dest, e)
    if failed:
        log.warning("共 %d 张精选图未能复制到 selected\\，报告里仍有完整记录", failed)
    if raw_copied:
        log.info("已同时复制 %d 个 RAW 原件到 selected\\（--copy-raw）", raw_copied)
    return count


def _write_reports(records: list[ImageRecord], cfg: Config, elapsed: float, src: str) -> None:
    out = cfg.out
    ensure_dir(out)
    if cfg.write_csv:
        try:
            report.write_csv(records, os.path.join(out, "report.csv"))
        except Exception as e:  # noqa: BLE001
            log.warning("CSV 报告写入失败：%s", e)
    if cfg.write_json:
        try:
            report.write_json(records, os.path.join(out, "report.json"))
        except Exception as e:  # noqa: BLE001
            log.warning("JSON 报告写入失败：%s", e)
    if cfg.write_html:
        try:
            report.write_html(
                records,
                os.path.join(out, "report.html"),
                title=f"自动挑图报告 · {os.path.basename(os.path.normpath(src))}",
                thumb_dir=os.path.join(out, "thumbs"),
                thumb_side=cfg.thumb_side,
            )
        except Exception as e:  # noqa: BLE001
            log.warning("HTML 报告写入失败：%s", e)
    try:
        meta = {
            "tool": "autopick",
            "version": __version__,
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "src": os.path.abspath(src),
            "out": os.path.abspath(out),
            "elapsed_sec": round(elapsed, 2),
            "config": _public_cfg(cfg),
            "summary": summarize(records),
        }
        with open(os.path.join(out, "run_meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
    except OSError as e:
        log.warning("run_meta.json 写入失败：%s", e)


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def run(src: str, cfg: Config, dry_run: bool = False) -> int:
    started = time.perf_counter()
    if not os.path.exists(src):
        log.error("源路径不存在：%s", src)
        return 2
    if dry_run:
        # dry-run 的承诺是「不建输出目录、不在源目录旁边留痕」。
        # 分析阶段仍会写缓存，这里把它改到系统临时目录，dry-run 才真的不产生 _pick 目录。
        if cfg.cache:
            cfg.cache_dir = os.path.join(tempfile.gettempdir(), "autopick-dryrun-cache")
        log.info("--dry-run：只分析，不创建输出目录、不写报告、不复制图片")
    src_display = os.path.abspath(src)
    log.info("源目录：%s", src_display)
    if not dry_run:
        log.info("输出目录：%s", os.path.abspath(cfg.out))

    # 1) 扫描
    records, skipped = scan_directory(src, cfg)
    if not records:
        if getattr(cfg, "only_fmt", None) == "raw":
            log.error("这个目录里没有 RAW 文件（--only-raw 只认 .cr2/.cr3/.nef/.arw/.dng 等相机原片）")
        elif getattr(cfg, "only_fmt", None) == "jpg":
            log.error("这个目录里没有 .jpg/.jpeg 文件（--only-jpg 只认 JPG）")
        else:
            log.error("没有找到图片（可用 --include 指定扩展名，或检查源目录）")
        return 2
    log.info("扫描到 %d 张图片%s", len(records), f"，{len(skipped)} 个文件无法 stat" if skipped else "")

    # 2) 分析
    _analyze_all(records, cfg)
    errors = sum(1 for r in records if r.error)
    if errors:
        log.warning("%d 张图片读取失败，已标记为 error", errors)

    # 3) AI 增强
    used_ai = _run_ai(records, cfg)

    # 4) 评分
    for rec in records:
        score_record(rec, cfg)

    # 5) 去重
    if records:
        try:
            groups = dedupe.group_records(records, cfg)
            dup = dedupe.resolve_duplicates(records, groups)
            log.info("相似图分组：%d 组，其中重复归并 %d 张", len(groups), dup)
        except Exception as e:  # noqa: BLE001
            log.warning("去重失败，已跳过：%s: %s", type(e).__name__, e)

    # 6) 筛选
    apply_selection(records, cfg)
    summary = summarize(records)

    # 7) 输出
    elapsed = time.perf_counter() - started
    if dry_run:
        if cfg.cache:
            log.info("--dry-run：分析缓存写在 %s（不落在源目录旁边）", cfg.cache_dir)
    else:
        ensure_dir(cfg.out)
        # 先清掉上次的旧产物，再写本次报告、再复制精选图
        _clean_stale_output(records, cfg)
        # 报告必须先生成：--copy-mode move 会把源图搬走，之后再抽缩略图就全是占位块。
        # 报告只依赖记录里的源路径与分数，不依赖 selected\ 是否已建好。
        _write_reports(records, cfg, elapsed, src)
        copied = _copy_selected(records, cfg)
        if copied:
            verb = {"move": "移动", "link": "链接"}.get(cfg.copy_mode, "复制")
            log.info("已%s %d 张精选图 -> %s", verb, copied, os.path.join(cfg.out, "selected"))

    # 8) 控制台摘要
    print()
    print("=" * 64)
    print(f"自动挑图完成 · 共 {summary['total']} 张 · 耗时 {fmt_duration(time.perf_counter() - started)}")
    print(f"  选中 {summary['selected']} 张 | 淘汰 {summary['rejected']} 张 | 重复 {summary['duplicate']} 张 | 坏图 {summary['error']} 张")
    print(f"  等级：S {summary['grade_S']} / A {summary['grade_A']} / B {summary['grade_B']} / C {summary['grade_C']} / D {summary['grade_D']}（含重复与淘汰图）")
    formats = summary.get("formats") or {}
    if formats:
        fmt_text = " / ".join(
            f"{k} {v}" for k, v in sorted(formats.items(), key=lambda kv: (-kv[1], str(kv[0])))
        )
        print(f"  格式：{fmt_text}")
    print(f"  AI 增强：{used_ai or '未启用（离线模式）'}")
    if not dry_run:
        print(f"  输出：{os.path.abspath(cfg.out)}")
        if cfg.copy_selected:
            print(f"  精选：{os.path.join(os.path.abspath(cfg.out), 'selected')}")
        else:
            print("  精选：未复制（--no-copy；去掉它才复制到 selected\\）")
        if cfg.write_html:
            print(f"  报告：{os.path.join(os.path.abspath(cfg.out), 'report.html')}")
    else:
        print("  （dry-run：没有创建输出目录，也没有写报告）")
    # 预览前 10 名
    ranked = sorted(
        [r for r in records if r.ok and r.verdict != "duplicate"], key=lambda r: r.rank
    )[:10]
    if ranked:
        print("\n  排名 top10：")
        for r in ranked:
            print(f"  {r.rank:>3}. [{r.grade}] {r.final_score:6.2f}  {r.rel}")
    print("=" * 64)
    return 0


# --------------------------------------------------------------------------- #
# 参数解析
# --------------------------------------------------------------------------- #
def _parse_weights(s: str) -> dict[str, float]:
    """argparse 用：解析 ``tech=0.35,aesthetic=0.25`` 并当场校验。

    以前非法键名（``foo=1``）、负数、全零都会静默通过，然后在 scoring 里退回
    算术平均 —— 用户以为权重生效了，其实没有。这里直接拒绝。
    """
    out: dict[str, float] = {}
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        k, sep, v = part.partition("=")
        if not sep:
            raise argparse.ArgumentTypeError(f"权重格式应为 tech=0.35,aesthetic=0.25，收到：{part}")
        key = k.strip()
        if key not in _WEIGHT_KEYS:
            raise argparse.ArgumentTypeError(
                f"未知维度 {key!r}，只能是 tech / aesthetic / content / semantic"
            )
        try:
            val = float(v)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{key} 的权重不是数字：{v.strip()!r}") from None
        if val < 0:
            raise argparse.ArgumentTypeError(f"{key} 的权重不能为负：{val}")
        out[key] = val
    if not out:
        raise argparse.ArgumentTypeError("权重不能为空，例如 --weights tech=0.5,aesthetic=0.5")
    if sum(out.values()) <= 0:
        raise argparse.ArgumentTypeError("权重总和必须 > 0（全零会让评分退回算术平均）")
    return out


def _positive_int(s: str) -> int:
    """argparse 用：要求正整数。``--top 0`` / ``--top -1`` 以前被静默当成「不限」，容易误用。"""
    try:
        value = int(s)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(f"需要正整数，收到：{s!r}") from exc
    if value < 1:
        raise argparse.ArgumentTypeError(f"需要正整数（>=1），收到：{value}")
    return value


def _min_int(minimum: int, label: str):
    """argparse 用：要求 >= minimum 的整数（如缩略图长边）。"""
    def parse(s: str) -> int:
        try:
            value = int(s)
        except (TypeError, ValueError) as exc:
            raise argparse.ArgumentTypeError(f"{label}需要整数，收到：{s!r}") from exc
        if value < minimum:
            raise argparse.ArgumentTypeError(f"{label}需要 >= {minimum}，收到：{value}")
        return value
    return parse


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="autopick",
        description="自动挑图：从本地文件夹里批量挑出质量高、构图好、不重复的图片。",
        epilog="示例：python -m autopick D:\\photos --out D:\\photos_pick --top 30 --desc \"亲子农场 户外 绿色\"",
    )
    p.add_argument("src", help="源目录（也支持单个图片文件）")
    p.add_argument("--out", "-o", default=None, help="输出目录（默认：源目录同级的 <目录名>_pick）")
    p.add_argument("--config", default=None, help="JSON 配置文件路径")
    p.add_argument("--top", type=_positive_int, default=None, help="最多选前 N 张（正整数）")
    p.add_argument("--keep-pct", type=float, default=None,
                   help="只选分数最高的这一比例（百分比，如 10 表示前 10%%）；"
                        "和 --top 同时给时谁更严用谁")
    p.add_argument("--auto-threshold", action="store_true",
                   help="自动找分数断崖：只选明显好于其余的那批（分数连续时不切，全保留）")
    p.add_argument("--min-score", type=float, default=None, help="选中门槛分（默认 60）")
    p.add_argument("--no-min", action="store_true", help="不启用最低分门槛（只要进 top 就选）")
    p.add_argument("--desc", default=None, help="目标描述，用于 AI 语义匹配（如：户外草地上的小孩）")
    p.add_argument("--weights", type=_parse_weights, default=None,
                   help="覆盖权重，如 tech=0.35,aesthetic=0.25,content=0.2,semantic=0.2")
    p.add_argument("--jobs", "-j", type=int, default=None, help="并行数（默认 min(CPU,8)）")
    p.add_argument("--executor", choices=["process", "thread"], default=None, help="并行方式，默认 process")
    p.add_argument("--include", action="append", default=None, help="额外包含的文件通配符，如 *.heic（可多次）")
    p.add_argument("--exclude", action="append", default=None, help="排除的目录名/通配符（可多次）")
    p.add_argument("--no-recursive", action="store_true", help="不递归子目录")
    p.add_argument("--no-cache", action="store_true", help="不使用分析缓存")
    p.add_argument("--flat", action="store_true", help="精选输出不保留源目录结构")
    p.add_argument("--copy-mode", choices=["copy", "move", "link"], default=None, help="精选图处理方式，默认 copy")
    p.add_argument("--no-copy", action="store_true", help="不复制精选图，只出报告")
    p.add_argument("--copy-raw", action="store_true",
                   help="精选图有配对 RAW 时，把 RAW 原件也复制到 selected\\（默认不复制）")
    p.add_argument("--no-raw-pair", action="store_true",
                   help="不做 RAW+JPG 配对（默认同名 RAW/JPG 合并为一张，用 JPG 评分）")
    p.add_argument("--dedupe", choices=["conservative", "balanced", "aggressive"], default=None,
                   help="去重严格程度：conservative=只并几乎一模一样的；"
                        "balanced=默认；aggressive=连曝光/白平衡变体一起并")
    fmt_grp = p.add_mutually_exclusive_group()
    fmt_grp.add_argument("--only-raw", action="store_true",
                         help="只扫相机 RAW（独立 RAW 按内嵌预览评分；不扫描 JPG）")
    fmt_grp.add_argument("--only-jpg", action="store_true",
                         help="只扫 .jpg/.jpeg（跳过 RAW、PNG、TIFF 等）")
    p.add_argument("--no-html", action="store_true", help="不生成 HTML 报告")
    p.add_argument("--no-csv", action="store_true", help="不生成 CSV")
    p.add_argument("--no-json", action="store_true", help="不生成 JSON")
    p.add_argument("--ai", choices=["auto", "off", "mock", "openai", "gemini", "ollama"], default=None,
                   help="视觉 AI 提供方：auto 自动探测（默认）；off 纯离线")
    p.add_argument("--ai-model", default=None, help="AI 模型名")
    p.add_argument("--ai-base-url", default=None, help="OpenAI 兼容端点（如本地 vLLM/中转）")
    p.add_argument("--ai-key", default=None, help="AI API Key（更推荐用环境变量）")
    p.add_argument("--ai-max", type=int, default=None, help="最多对前 N 张做 AI 分析（0=全部）")
    p.add_argument("--thumb-side", type=_min_int(16, "缩略图长边"), default=None, help="报告缩略图长边（默认 360，最小 16）")
    p.add_argument("--verbose", "-v", action="store_true", help="输出调试日志")
    p.add_argument("--dry-run", action="store_true", help="只分析不写文件")
    p.add_argument("--version", action="version", version=f"autopick {__version__}")
    return p


def _apply_args(cfg: Config, args: argparse.Namespace, src: str) -> None:
    if args.out:
        cfg.out = args.out
    else:
        src_abs = os.path.abspath(src)
        parent = os.path.dirname(src_abs)
        base = os.path.basename(os.path.normpath(src_abs))
        cfg.out = os.path.join(parent, f"{base}_pick" if os.path.isdir(src_abs) else "autopick_out")
    if args.top is not None:
        cfg.top = args.top
    if args.keep_pct is not None:
        cfg.keep_pct = args.keep_pct
    if args.auto_threshold:
        cfg.auto_threshold = True
    if args.min_score is not None:
        cfg.min_score = args.min_score
    if args.no_min:
        cfg.enforce_min_score = False
    if args.desc:
        cfg.desc = args.desc
    if args.weights:
        cfg.weights = args.weights
    if args.jobs is not None:
        cfg.jobs = args.jobs
        if args.jobs <= 0:
            log.warning("--jobs %d 无意义，按自动（%d 个并行）处理", args.jobs, cfg.resolved_jobs())
    if args.executor:
        cfg.executor = args.executor
    if args.include:
        cfg.include = args.include
    if args.exclude:
        cfg.exclude = args.exclude
    if args.no_recursive:
        cfg.recursive = False
    if args.no_cache:
        cfg.cache = False
    if args.flat:
        cfg.keep_structure = False
    if args.copy_mode:
        cfg.copy_mode = args.copy_mode
    if args.no_copy:
        cfg.copy_selected = False
    if args.copy_raw:
        cfg.copy_raw = True
    if args.no_raw_pair:
        cfg.raw_pair = False
    if args.dedupe:
        cfg.dedupe_mode = args.dedupe
    if args.only_raw:
        cfg.only_fmt = "raw"
    elif args.only_jpg:
        cfg.only_fmt = "jpg"
    if args.no_html:
        cfg.write_html = False
    if args.no_csv:
        cfg.write_csv = False
    if args.no_json:
        cfg.write_json = False
    if args.ai:
        cfg.ai_provider = args.ai
    if args.ai_model:
        cfg.ai_model = args.ai_model
    if args.ai_base_url:
        cfg.ai_base_url = args.ai_base_url
    if args.ai_key:
        cfg.ai_api_key = args.ai_key
    if args.ai_max is not None:
        if args.ai_max < 0:
            log.warning("--ai-max %d 视为 0（全部分析）", args.ai_max)
        cfg.ai_max_images = max(0, args.ai_max)
    if args.thumb_side is not None:
        cfg.thumb_side = args.thumb_side


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows 控制台中文兜底
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    setup_logging(verbose="--verbose" in (argv or sys.argv) or "-v" in (argv or sys.argv))
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config)
        _apply_args(cfg, args, args.src)
        return run(args.src, cfg, dry_run=args.dry_run)
    except KeyboardInterrupt:
        log.warning("用户中断")
        return 130
    except Exception as e:  # noqa: BLE001 - 顶层兜底，给用户可读报错
        log.error("运行失败：%s: %s", type(e).__name__, e)
        if os.environ.get("AUTOPICK_DEBUG"):
            raise
        return 1
