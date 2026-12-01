# -*- coding: utf-8 -*-
"""autopick 网页版服务端。

零第三方依赖（只用标准库 + 项目已有的 Pillow/numpy），提供：

    GET  /                    前端页面
    GET  /api/state?full=1    任务状态 + （可选）全部结果
    GET  /api/thumb/<key>     缩略图（420px JPEG）
    GET  /api/preview/<key>   大图预览（1800px JPEG）
    POST /api/analyze         开始分析（后台线程，立即返回）
    POST /api/select          手动选中/取消单张
    POST /api/reset-select    恢复「按规则自动选中」
    POST /api/export          把当前选中复制到 selected/
    POST /api/report          生成并打开 HTML 报告
    POST /api/browse          弹出系统文件夹选择框
    POST /api/open            用资源管理器打开目录

启动：
    python webapp/server.py                # 默认 http://127.0.0.1:8765
    python webapp/server.py --port 9000 --no-browser
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import io
import json
import os
import subprocess
import sys
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from PIL import Image  # noqa: E402

from autopick import __version__, dedupe  # noqa: E402
from autopick import cli as cli_mod  # noqa: E402
from autopick.cache import AnalysisCache  # noqa: E402
from autopick.config import Config  # noqa: E402
from autopick.models import ImageRecord  # noqa: E402
from autopick.scan import scan_directory  # noqa: E402
from autopick.scoring import apply_selection, score_record, summarize  # noqa: E402
from autopick.util import ensure_dir, load_image  # noqa: E402

WEB_DIR = os.path.dirname(os.path.abspath(__file__))
INDEX_HTML = os.path.join(WEB_DIR, "index.html")
THUMB_SIDE = 420
PREVIEW_SIDE = 1800

# 前端「口味预设」：不同拍摄场景下权重侧重不同
WEIGHT_PRESETS: dict[str, dict[str, float]] = {
    "balanced": {"tech": 0.35, "aesthetic": 0.25, "content": 0.20, "semantic": 0.20},
    "quality": {"tech": 0.55, "aesthetic": 0.25, "content": 0.10, "semantic": 0.10},
    "aesthetic": {"tech": 0.25, "aesthetic": 0.45, "content": 0.15, "semantic": 0.15},
    "content": {"tech": 0.20, "aesthetic": 0.20, "content": 0.30, "semantic": 0.30},
}


# --------------------------------------------------------------------------- #
# 全局状态
# --------------------------------------------------------------------------- #
def _key(path: str) -> str:
    """路径 -> 稳定的短 key（用作前端图片 URL）。"""
    return hashlib.sha1(path.encode("utf-8", "replace")).hexdigest()[:14]


class State:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.records: list[ImageRecord] = []
        self.by_key: dict[str, ImageRecord] = {}
        self.thumbs: dict[str, bytes] = {}
        self.preview: dict[str, bytes] = {}
        self.src = ""
        self.out = ""
        self.summary: dict = {}
        self.cfg: dict = {}
        self.job: dict = {
            "status": "idle",   # idle / running / done / error
            "phase": "",
            "done": 0,
            "total": 0,
            "message": "",
            "error": None,
            "started": 0.0,
            "elapsed": 0.0,
            "src": "",
            "out": "",
            "ai": None,
        }

    def reset(self) -> None:
        self.records = []
        self.by_key = {}
        self.thumbs = {}
        self.preview = {}
        self.summary = {}
        self.job.update(
            status="idle", phase="", done=0, total=0, message="", error=None,
            started=0.0, elapsed=0.0, ai=None,
        )


STATE = State()


def _job(**kw) -> None:
    with STATE.lock:
        STATE.job.update(kw)


def _job_snapshot() -> dict:
    with STATE.lock:
        return dict(STATE.job)


# --------------------------------------------------------------------------- #
# 分析流程（后台线程）
# --------------------------------------------------------------------------- #
def _analyze_pool(pending: list[ImageRecord], cfg: Config, jobs: int,
                  base_done: int, total: int) -> dict[str, dict]:
    """并行分析，带进度回报。线程池实现，避免 Windows 下进程池在服务里的坑。"""
    results: dict[str, dict] = {}
    n = 0
    if jobs <= 1 or len(pending) <= 2:
        for rec in pending:
            results[rec.path] = cli_mod.analyze_one(rec.path, cfg)
            n += 1
            _job(done=base_done + n)
        return results
    with cf.ThreadPoolExecutor(max_workers=jobs) as ex:
        futures = {ex.submit(cli_mod.analyze_one, rec.path, cfg): rec for rec in pending}
        for fut in cf.as_completed(futures):
            rec = futures[fut]
            try:
                results[rec.path] = fut.result()
            except Exception as e:  # noqa: BLE001 - 单张失败不阻断
                results[rec.path] = {"path": rec.path, "error": f"分析异常: {type(e).__name__}: {e}"}
            n += 1
            if n % 5 == 0 or n == len(pending):
                _job(done=base_done + n)
    return results


def _resolve_out(src: str, out_opt: str) -> str:
    if out_opt.strip():
        return os.path.abspath(os.path.expanduser(out_opt.strip().strip('"')))
    if os.path.isdir(src):
        parent = os.path.dirname(src)
        base = os.path.basename(os.path.normpath(src))
        return os.path.join(parent, f"{base}_pick")
    return os.path.join(os.path.dirname(src), "autopick_out")


def run_job(opts: dict) -> None:
    """完整流水线：扫描 → 分析 → AI → 评分 → 去重 → 筛选 → 复制 → 报告。"""
    t0 = time.perf_counter()
    try:
        cfg = Config()
        cfg.executor = "thread"          # 服务内用线程池
        cfg.cache = bool(opts.get("cache", True))
        cfg.recursive = bool(opts.get("recursive", True))
        cfg.copy_selected = bool(opts.get("copy_selected", False))  # 默认不复制，点「导出选中」才复制
        cfg.copy_mode = opts.get("copy_mode") or "copy"
        cfg.keep_structure = bool(opts.get("keep_structure", True))
        cfg.raw_pair = bool(opts.get("raw_pair", True))
        cfg.copy_raw = bool(opts.get("copy_raw", False))
        dedupe_mode = (opts.get("dedupe_mode") or "").strip().lower()
        if dedupe_mode in ("conservative", "balanced", "aggressive"):
            cfg.dedupe_mode = dedupe_mode
        only_fmt = (opts.get("only_fmt") or "").strip().lower()
        if only_fmt in ("raw", "jpg"):
            cfg.only_fmt = only_fmt
        cfg.desc = (opts.get("desc") or "").strip() or None
        cfg.ai_provider = opts.get("ai") or "auto"
        cfg.ai_max_images = int(opts.get("ai_max") or 0)
        cfg.thumb_side = 360

        preset = opts.get("preset") or "balanced"
        cfg.weights = dict(WEIGHT_PRESETS.get(preset, WEIGHT_PRESETS["balanced"]))

        top = opts.get("top")
        cfg.top = int(top) if top not in (None, "", 0, "0") else None
        try:
            cfg.min_score = float(opts.get("min_score") if opts.get("min_score") not in (None, "") else 60)
        except (TypeError, ValueError):
            cfg.min_score = 60.0
        cfg.enforce_min_score = bool(opts.get("enforce_min", True))
        keep_pct = opts.get("keep_pct")
        try:
            cfg.keep_pct = float(keep_pct) if keep_pct not in (None, "") else 0.0
        except (TypeError, ValueError):
            cfg.keep_pct = 0.0
        cfg.auto_threshold = bool(opts.get("auto_threshold", False))
        jobs = int(opts.get("jobs") or 0)
        cfg.jobs = jobs

        src = (opts.get("src") or "").strip().strip('"')
        if not src:
            raise ValueError("请填写图片文件夹路径")
        src = os.path.abspath(os.path.expanduser(src))
        if not os.path.exists(src):
            raise ValueError(f"路径不存在：{src}")

        out = _resolve_out(src, opts.get("out") or "")
        cfg.out = out
        STATE.src, STATE.out = src, out

        with STATE.lock:
            STATE.records = []
            STATE.by_key = {}
            STATE.thumbs = {}
            STATE.preview = {}
            STATE.summary = {}

        _job(status="running", phase="扫描中", done=0, total=0, message="",
             error=None, started=t0, elapsed=0.0, src=src, out=out, ai=None)

        records, skipped = scan_directory(src, cfg)
        if not records:
            if cfg.only_fmt == "raw":
                raise ValueError("这个文件夹里没有 RAW 文件（.cr2/.cr3/.nef/.arw/.dng 等）。把「只看格式」改成「全部格式」再试。")
            if cfg.only_fmt == "jpg":
                raise ValueError("这个文件夹里没有 .jpg/.jpeg 文件。把「只看格式」改成「全部格式」再试。")
            raise ValueError("没有找到图片。检查目录里是否有 jpg / png / webp 等文件，或路径是否选对。")

        with STATE.lock:
            STATE.records = records
            STATE.by_key = {_key(r.path): r for r in records}
        total = len(records)
        _job(total=total, phase="分析中",
             message=f"共 {total} 张图片" + (f"（{len(skipped)} 个文件读取失败已跳过）" if skipped else ""))

        # ---- 分析（带缓存） ----
        cache = AnalysisCache(os.path.join(cfg.out, cfg.cache_dir), enabled=cfg.cache).load()
        pending: list[ImageRecord] = []
        for rec in records:
            hit = cache.get(rec, cfg)
            if hit is not None:
                cli_mod._apply_result(rec, hit)
            else:
                pending.append(rec)
        done0 = len(records) - len(pending)
        if done0:
            _job(done=done0, message=f"缓存命中 {done0} 张，待分析 {len(pending)} 张")
        if pending:
            results = _analyze_pool(pending, cfg, cfg.resolved_jobs(), done0, total)
            for rec in pending:
                res = results.get(rec.path, {"path": rec.path, "error": "分析无结果"})
                cli_mod._apply_result(rec, res)
                if not res.get("error"):
                    cache.put(rec, cfg, res)
        cache.save()

        # ---- AI 可选增强 ----
        used_ai = None
        if cfg.ai_provider != "off":
            _job(phase="AI 增强", message="检测可用的视觉 AI…")
            try:
                used_ai = cli_mod._run_ai(records, cfg)
            except Exception as e:  # noqa: BLE001 - AI 失败不影响主流程
                used_ai = None
                print(f"[warn] AI 阶段失败：{e}", file=sys.stderr)
        _job(ai=used_ai)

        # ---- 评分 ----
        _job(phase="评分中", message="加权计算最终分…")
        for rec in records:
            score_record(rec, cfg)

        # ---- 去重 ----
        _job(phase="去重中", message="相似图分组…")
        try:
            groups = dedupe.group_records(records, cfg)
            dedupe.resolve_duplicates(records, groups)
        except Exception as e:  # noqa: BLE001
            print(f"[warn] 去重失败：{e}", file=sys.stderr)

        # ---- 筛选 ----
        apply_selection(records, cfg)
        summary = summarize(records)

        # ---- 输出 ----
        _job(phase="生成报告", message="复制精选图 + 写报告…")
        ensure_dir(cfg.out)
        copied = cli_mod._copy_selected(records, cfg)
        cli_mod._write_reports(records, cfg, time.perf_counter() - t0, src)

        with STATE.lock:
            STATE.records = records
            STATE.summary = summary
            STATE.cfg = cfg.to_dict()
            STATE.cfg.pop("ai_api_key", None)
        _job(status="done", phase="完成", done=total,
             elapsed=round(time.perf_counter() - t0, 2),
             message=f"选中 {summary.get('selected', 0)} 张，已复制 {copied} 张到 selected/")
    except Exception as e:  # noqa: BLE001 - 顶层兜底
        traceback.print_exc()
        _job(status="error", phase="出错", error=f"{type(e).__name__}: {e}")


# --------------------------------------------------------------------------- #
# 图像处理
# --------------------------------------------------------------------------- #
def _encode_jpeg(path: str, side: int, quality: int = 84) -> bytes:
    loaded = load_image(path, side)
    img = loaded.image.copy()
    img.thumbnail((side, side), Image.LANCZOS)
    if img.mode != "RGB":
        img = img.convert("RGB")
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality, optimize=True)
    return buf.getvalue()


def _get_thumb(key: str) -> bytes | None:
    with STATE.lock:
        cached = STATE.thumbs.get(key)
        rec = STATE.by_key.get(key)
    if cached is not None:
        return cached
    if rec is None or not rec.ok:
        return None
    try:
        data = _encode_jpeg(rec.path, THUMB_SIDE, 84)
    except Exception:  # noqa: BLE001
        return None
    with STATE.lock:
        STATE.thumbs[key] = data
    return data


def _get_preview(key: str) -> bytes | None:
    with STATE.lock:
        cached = STATE.preview.get(key)
        rec = STATE.by_key.get(key)
    if cached is not None:
        return cached
    if rec is None or not rec.ok:
        return None
    try:
        data = _encode_jpeg(rec.path, PREVIEW_SIDE, 88)
    except Exception:  # noqa: BLE001
        return None
    with STATE.lock:
        STATE.preview[key] = data
    return data


def _sync_selected_dir(records: list[ImageRecord], cfg: Config) -> int:
    """导出前清掉 selected/ 里「已不在当前勾选列表」的旧文件，让目录内容和勾选一致。"""
    dest_root = os.path.join(cfg.out, "selected")
    if not os.path.isdir(dest_root):
        return 0
    keep: set[str] = set()
    for rec in records:
        if rec.verdict != "selected":
            continue
        rel = rec.rel if cfg.keep_structure else rec.name
        keep.add(os.path.normcase(os.path.abspath(os.path.join(dest_root, rel))))
    removed = 0
    for dirpath, _dirnames, filenames in os.walk(dest_root):
        for fn in filenames:
            p = os.path.normcase(os.path.abspath(os.path.join(dirpath, fn)))
            if p in keep:
                continue
            try:
                os.remove(p)
                removed += 1
            except OSError:
                pass
    return removed


# --------------------------------------------------------------------------- #
# 序列化
# --------------------------------------------------------------------------- #
def record_to_item(rec: ImageRecord) -> dict:
    ai = rec.ai or {}
    return {
        "key": _key(rec.path),
        "name": rec.name,
        "rel": rec.rel,
        "path": rec.path,
        "width": rec.width,
        "height": rec.height,
        "fmt": rec.fmt,
        "raw_path": rec.raw_path or "",
        "size": rec.size,
        "mtime": rec.mtime,
        "score": round(float(rec.final_score or 0), 1),
        "grade": rec.grade or "",
        "rank": rec.rank or 0,
        "verdict": rec.verdict or "candidate",
        "group_id": rec.group_id or "",
        "scores": {k: round(float(v), 1) for k, v in (rec.scores or {}).items()},
        "reasons": (rec.reasons or [])[:4],
        "error": rec.error,
        "duplicate_of": rec.duplicate_of,
        "ai_scene": ai.get("scene") if isinstance(ai, dict) else None,
        "ai_tags": (ai.get("tags") or [])[:6] if isinstance(ai, dict) else [],
        "exif_date": rec.exif_date,
    }


def state_payload(full: bool = False) -> dict:
    job = _job_snapshot()
    with STATE.lock:
        summary = dict(STATE.summary or {})
        records = list(STATE.records)
    payload: dict = {"job": job, "summary": summary, "version": __version__}
    if full or job.get("status") in ("done", "error"):
        items = [record_to_item(r) for r in records]
        sizes: dict[str, int] = {}
        for r in records:
            if r.group_id:
                sizes[r.group_id] = sizes.get(r.group_id, 0) + 1
        for it in items:
            it["group_size"] = sizes.get(it.get("group_id") or "", 0)
        payload["items"] = items
    return payload


# --------------------------------------------------------------------------- #
# 文件夹选择框（Windows）
# --------------------------------------------------------------------------- #
def pick_folder(initial: str = "") -> str:
    ps = (
        "Add-Type -AssemblyName System.Windows.Forms | Out-Null;"
        "$d = New-Object System.Windows.Forms.FolderBrowserDialog;"
        "$d.Description = '选择图片文件夹';"
        "$d.ShowNewFolderButton = $false;"
        f"if ('{initial}') {{ $d.SelectedPath = '{initial}' }};"
        "$r = $d.ShowDialog();"
        "if ($r -eq [System.Windows.Forms.DialogResult]::OK) { Write-Output $d.SelectedPath }"
    )
    if '%' in initial or "'" in initial:
        ps = ps.replace(f"if ('{initial}') {{ $d.SelectedPath = '{initial}' }};", "")
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-STA", "-Command", ps],
            capture_output=True, text=True, timeout=600,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return (r.stdout or "").strip()
    except Exception:  # noqa: BLE001
        return ""


def open_path(path: str) -> bool:
    try:
        if os.path.isdir(path) or os.path.isfile(path):
            os.startfile(path)  # noqa: S606 - 本地桌面工具，用户点开自己的目录
            return True
    except Exception:  # noqa: BLE001
        pass
    return False


# --------------------------------------------------------------------------- #
# HTTP 处理
# --------------------------------------------------------------------------- #
class Handler(BaseHTTPRequestHandler):
    server_version = "autopick-web"

    def log_message(self, fmt, *args):  # 静音访问日志
        pass

    # ---- 基础 ----
    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def _read_json(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0:
            return {}
        try:
            return json.loads(self.rfile.read(n).decode("utf-8"))
        except Exception:  # noqa: BLE001
            return {}

    # ---- GET ----
    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            if path in ("/", "/index.html"):
                with open(INDEX_HTML, "rb") as f:
                    self._send(200, f.read(), "text/html; charset=utf-8")
            elif path == "/api/state":
                full = "full=1" in (parsed.query or "")
                self._json(state_payload(full))
            elif path.startswith("/api/thumb/"):
                key = path[len("/api/thumb/"):]
                data = _get_thumb(key)
                if data is None:
                    self._send(404, b"", "image/jpeg")
                else:
                    self._send(200, data, "image/jpeg")
            elif path.startswith("/api/preview/"):
                key = path[len("/api/preview/"):]
                data = _get_preview(key)
                if data is None:
                    self._send(404, b"", "image/jpeg")
                else:
                    self._send(200, data, "image/jpeg")
            elif path == "/api/health":
                self._json({"ok": True, "version": __version__})
            else:
                self._send(404, b"not found", "text/plain; charset=utf-8")
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self._json({"ok": False, "error": f"{type(e).__name__}: {e}"}, 500)

    # ---- POST ----
    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        try:
            body = self._read_json()
            if path == "/api/analyze":
                with STATE.lock:
                    if STATE.job.get("status") == "running":
                        self._json({"ok": False, "error": "已有任务在运行，请等待完成"})
                        return
                    STATE.reset()
                    STATE.job["status"] = "running"
                t = threading.Thread(target=run_job, args=(body,), daemon=True)
                t.start()
                self._json({"ok": True})
            elif path == "/api/select":
                key = str(body.get("key") or "")
                verdict = str(body.get("verdict") or "")
                if verdict not in ("selected", "rejected", "candidate", "duplicate", "error"):
                    self._json({"ok": False, "error": "未知 verdict"})
                    return
                with STATE.lock:
                    rec = STATE.by_key.get(key)
                    if rec is None:
                        self._json({"ok": False, "error": "找不到该图"})
                        return
                    rec.verdict = verdict
                    STATE.summary = summarize(STATE.records)
                self._json({"ok": True})
            elif path == "/api/reset-select":
                cfg = Config()
                data = STATE.cfg or {}
                for k, v in data.items():
                    if k in Config.__dataclass_fields__ and k != "ai_api_key":
                        setattr(cfg, k, v)
                with STATE.lock:
                    apply_selection(STATE.records, cfg)
                    STATE.summary = summarize(STATE.records)
                self._json({"ok": True})
            elif path == "/api/export":
                cfg = Config()
                data = STATE.cfg or {}
                for k, v in data.items():
                    if k in Config.__dataclass_fields__ and k != "ai_api_key":
                        setattr(cfg, k, v)
                if not STATE.records:
                    self._json({"ok": False, "error": "还没有分析结果"})
                    return
                cfg.copy_selected = True
                cfg.copy_mode = str(body.get("mode") or cfg.copy_mode or "copy")
                with STATE.lock:
                    removed = _sync_selected_dir(STATE.records, cfg)
                    n = cli_mod._copy_selected(STATE.records, cfg)
                dest = os.path.join(cfg.out, "selected")
                self._json({"ok": True, "count": n, "removed": removed, "dest": dest})
            elif path == "/api/report":
                if not STATE.records or not STATE.out:
                    self._json({"ok": False, "error": "还没有分析结果"})
                    return
                path_html = os.path.join(STATE.out, "report.html")
                if not os.path.isfile(path_html):
                    cfg = Config()
                    for k, v in (STATE.cfg or {}).items():
                        if k in Config.__dataclass_fields__ and k != "ai_api_key":
                            setattr(cfg, k, v)
                    cli_mod._write_reports(STATE.records, cfg, 0.0, STATE.src)
                ok = open_path(path_html)
                self._json({"ok": True, "opened": ok, "path": path_html})
            elif path == "/api/browse":
                initial = str(body.get("initial") or "")
                self._json({"ok": True, "path": pick_folder(initial)})
            elif path == "/api/open":
                target = str(body.get("path") or STATE.out or "")
                self._json({"ok": open_path(target), "path": target})
            elif path == "/api/clear-thumbs":
                with STATE.lock:
                    STATE.thumbs.clear()
                    STATE.preview.clear()
                self._json({"ok": True})
            else:
                self._send(404, b"not found", "text/plain; charset=utf-8")
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self._json({"ok": False, "error": f"{type(e).__name__}: {e}"}, 500)


# --------------------------------------------------------------------------- #
# 入口
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass

    ap = argparse.ArgumentParser(description="autopick 网页版服务")
    ap.add_argument("--port", type=int, default=8765, help="端口（默认 8765，被占用自动 +1）")
    ap.add_argument("--host", default="127.0.0.1", help="绑定地址（默认仅本机）")
    ap.add_argument("--no-browser", action="store_true", help="启动后不自动打开浏览器")
    args = ap.parse_args(argv)

    if not os.path.isfile(INDEX_HTML):
        print(f"找不到前端文件：{INDEX_HTML}", file=sys.stderr)
        return 2

    httpd = None
    port = args.port
    for _ in range(20):
        try:
            httpd = ThreadingHTTPServer((args.host, port), Handler)
            break
        except OSError:
            port += 1
    if httpd is None:
        print("端口被占用，启动失败", file=sys.stderr)
        return 2

    url = f"http://{args.host}:{port}/"
    print("=" * 60)
    print("  autopick 网页版已启动")
    print(f"  地址：{url}")
    print("  关闭这个窗口即停止服务")
    print("=" * 60)
    if not args.no_browser:
        threading.Thread(target=lambda: (time.sleep(0.4), webbrowser.open(url)), daemon=True).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
