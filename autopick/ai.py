# -*- coding: utf-8 -*-
"""AI 可选增强层：内容识别（有无人/水印/场景）与语义匹配（CONTRACT 3.5）。

设计原则：
    - **默认离线**：只有显式启用 provider（``cfg.ai_provider`` 非 ``auto``/``off``，
      或 auto 探测到可用通道）时才联网；测试/演示走 ``mock``，绝不联网。
    - **失败软降级**：任何网络错误、超时、坏 JSON、图片解码失败都只写进
      ``record.ai = {"ok": False, "error": ...}``，绝不向上抛异常、不中断整批。
    - **只用标准库 + Pillow**：HTTP 一律 ``urllib.request``，图片用 PIL 编码为 JPEG。
    - **不写死密钥**：key 只从 ``cfg.ai_api_key`` 或环境变量读取，不落盘、不进报告。

支持的 provider：
    ``openai``  —— OpenAI 兼容 ``/chat/completions``（vision，data URI 传图）
    ``gemini``  —— Google Gemini ``v1beta generateContent``（inlineData 传图）
    ``ollama``  —— 本机 ``/api/chat``（images 字段传 base64）
    ``mock``    —— 不联网，按文件名哈希生成稳定伪结果（测试/演示用）
    ``auto``    —— 依次探测 openai → gemini → ollama，都没有则离线（None）
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import socket
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable
from urllib.parse import urlsplit

from .config import Config
from .models import AiResult, ImageRecord
from .util import load_image, log

# --------------------------------------------------------------------------- #
# 常量（全部可被 cfg / 环境变量覆盖）
# --------------------------------------------------------------------------- #
DEFAULT_OPENAI_BASE = "https://api.openai.com/v1"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_GEMINI_MODEL = "gemini-2.0-flash"
DEFAULT_OLLAMA_BASE = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "qwen2.5vl:7b"
DEFAULT_TIMEOUT = 60.0

OLLAMA_PROBE_TIMEOUT = 0.5      # CONTRACT：ollama 端口探测 connect 超时 0.5s
MAX_RETRIES = 2                 # 失败重试 2 次（共 3 次尝试）
RETRY_BACKOFF = (1.0, 2.0)      # 指数退避 1s / 2s
AI_IMAGE_MAX_SIDE = 768         # 传给视觉模型的图片长边（省 token，够看清主体）
AI_JPEG_QUALITY = 85
MAX_TAGS = 12

# AI 结果字段（与 models.AiResult 保持一致，供测试/调用方自检）
AI_RESULT_FIELDS: tuple[str, ...] = (
    "ok", "content_score", "semantic_score", "has_person", "person_count",
    "watermark", "scene", "tags", "reason", "error", "provider",
)

_MOCK_SCENES = [
    "户外/草地", "室内/客厅", "海边/沙滩", "城市/街道", "山野/树林",
    "餐厅/桌面", "室内/窗边", "夜景/灯光", "天空/云层", "舞台/布景",
]
_MOCK_TAGS = [
    "人像", "风景", "宠物", "食物", "建筑", "植物", "天空", "水面",
    "夜景", "运动", "静物", "旅行",
]


# --------------------------------------------------------------------------- #
# 结果字典小工具
# --------------------------------------------------------------------------- #
def _make_result(
    provider: str,
    ok: bool = False,
    content_score: float | None = None,
    semantic_score: float | None = None,
    has_person: bool | None = None,
    person_count: int | None = None,
    watermark: bool | None = None,
    scene: str | None = None,
    tags: list[str] | None = None,
    reason: str = "",
    error: str | None = None,
) -> dict[str, Any]:
    """构造一条符合 CONTRACT 的 AI 结果 dict（字段齐全，缺失项为 None/空）。"""
    return AiResult(
        ok=ok,
        content_score=content_score,
        semantic_score=semantic_score,
        has_person=has_person,
        person_count=person_count,
        watermark=watermark,
        scene=scene,
        tags=list(tags or []),
        reason=reason or "",
        error=error,
        provider=provider or "",
    ).to_dict()


def _clean_error(exc: BaseException, limit: int = 300) -> str:
    """把异常压成一行可读错误文本（截断，避免报告里出现超长堆栈）。"""
    text = f"{type(exc).__name__}: {exc}".strip()
    return text[:limit]


def _coerce_score(value: Any) -> float | None:
    """把模型给的分数容错转成 0-100 的 float；非法值返回 None。"""
    if isinstance(value, bool) or value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if v != v or v in (float("inf"), float("-inf")):  # NaN / inf
        return None
    return round(max(0.0, min(100.0, v)), 2)


def _coerce_bool(value: Any) -> bool | None:
    """把 True/False/"true"/1/0 等容错转成 bool；无法判断返回 None。"""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return bool(value) if value in (0, 1) else None
    if isinstance(value, str):
        s = value.strip().lower()
        if s in ("true", "yes", "y", "1", "是", "有"):
            return True
        if s in ("false", "no", "n", "0", "否", "无"):
            return False
    return None


def _coerce_int(value: Any) -> int | None:
    """把模型给的人数容错转成非负整数；非法值返回 None。"""
    if isinstance(value, bool) or value is None:
        return None
    try:
        v = int(float(value))
    except (TypeError, ValueError):
        return None
    return max(0, v)


def _coerce_str(value: Any) -> str | None:
    """把模型给的字符串字段清洗成非空 str；空值返回 None。"""
    if value is None or isinstance(value, (bool, int, float)):
        return None
    s = str(value).strip()
    return s or None


def _coerce_tags(value: Any) -> list[str]:
    """把 tags 容错转成去重后的字符串列表（最多 MAX_TAGS 个）。"""
    if isinstance(value, str):
        raw: list[Any] = [x for x in value.replace("、", ",").replace("，", ",").split(",")]
    elif isinstance(value, (list, tuple, set)):
        raw = list(value)
    else:
        return []
    out: list[str] = []
    for item in raw:
        s = _coerce_str(item)
        if s and s not in out:
            out.append(s)
        if len(out) >= MAX_TAGS:
            break
    return out


# --------------------------------------------------------------------------- #
# 提示词与响应解析
# --------------------------------------------------------------------------- #
def build_prompt(desc: str | None = None) -> str:
    """构造要求模型只输出严格 JSON 的提示词。

    参数：
        desc：目标描述；不传时不要求 ``semantic_score``（结果里该字段为 None）。

    返回：
        中文提示词文本，明确列出 JSON 字段与评分标准。
    """
    lines = [
        "你是严格的图片质量审核助手。请观察这张图片，只输出一个 JSON 对象，",
        "不要输出任何解释、注释或 markdown 代码块。",
        "",
        "JSON 必须包含以下字段：",
        '{"content_score": 0-100 的整数, "has_person": true 或 false, '
        '"person_count": 非负整数, "watermark": true 或 false, '
        '"scene": "简短场景描述", "tags": ["标签1", "标签2"], "reason": "一句话中文理由"}',
        "",
        "content_score 含义：画面内容质量——主体是否清楚、有无严重遮挡、构图是否完整；",
        "若出现水印、台标或大面积文字，应明显扣分；reason 用中文说明扣分/加分原因。",
    ]
    if desc:
        lines += [
            "",
            "另外必须输出 semantic_score（0-100 的整数）：表示这张图与下面「目标描述」的匹配程度，",
            "完全不相关为 0，高度相关为 100。",
            f"目标描述：{desc}",
        ]
    return "\n".join(lines)


def _strip_code_fence(text: str) -> str:
    """去掉 markdown ```json ... ``` 围栏，返回围栏内的内容；没有围栏原样返回。"""
    if "```" not in text:
        return text
    chunks = text.split("```")
    best = ""
    for i, chunk in enumerate(chunks):
        if i % 2 == 0:
            continue  # 只取围栏内部（奇数下标）
        c = chunk.strip()
        low = c.lower()
        if low.startswith("json"):
            c = c[4:].lstrip()
        if "{" in c and len(c) > len(best):
            best = c
    return best or text


def _try_json_object(text: str) -> dict[str, Any]:
    """尝试从一段文本里解析 JSON 对象；失败返回空 dict（不抛异常）。"""
    s = (text or "").strip()
    if not s:
        return {}
    for candidate in (s,):
        try:
            data = json.loads(candidate)
        except (ValueError, TypeError):
            data = None
        if isinstance(data, dict):
            return data
        if isinstance(data, list) and data and isinstance(data[0], dict):
            return data[0]
    # 兜底：截取第一个 { 到最后一个 }（容忍前后噪声 / 前后缀文字）
    start = s.find("{")
    end = s.rfind("}")
    if start >= 0 and end > start:
        try:
            data = json.loads(s[start:end + 1])
        except (ValueError, TypeError):
            return {}
        if isinstance(data, dict):
            return data
        if isinstance(data, list) and data and isinstance(data[0], dict):
            return data[0]
    return {}


def _parse_ai_json(text: str | None) -> dict[str, Any]:
    """从模型返回文本中尽力提取 JSON 对象，失败返回空 dict。

    容错场景：
        - markdown ```json 围栏；
        - JSON 前后夹带说明文字 / 噪声；
        - 半截 JSON、纯垃圾文本、空字符串 → 返回 ``{}``（绝不抛异常）。
    """
    if not isinstance(text, str) or not text.strip():
        return {}
    cleaned = _strip_code_fence(text)
    data = _try_json_object(cleaned)
    if data:
        return data
    if cleaned != text:
        data = _try_json_object(text)
        if data:
            return data
    return {}


def _first_present(data: dict[str, Any], names: tuple[str, ...]) -> Any:
    """按候选字段名顺序取第一个存在的值（兼容不同模型的字段别名）。"""
    for name in names:
        if name in data:
            return data[name]
    return None


# 字段别名：宽松兼容模型偶发的同义字段名
_ALIASES: dict[str, tuple[str, ...]] = {
    "content_score": ("content_score", "content", "quality_score", "content_quality"),
    "semantic_score": ("semantic_score", "semantic", "match_score", "relevance_score"),
    "has_person": ("has_person", "person", "contains_person", "people"),
    "person_count": ("person_count", "people_count", "persons", "num_people"),
    "watermark": ("watermark", "has_watermark", "watermarked"),
    "scene": ("scene", "scene_type", "location", "setting"),
    "tags": ("tags", "keywords", "labels"),
    "reason": ("reason", "explanation", "comment", "why"),
}


def _normalize_result(
    data: dict[str, Any] | None,
    provider: str,
    want_semantic: bool,
) -> dict[str, Any]:
    """把解析出的 JSON 归一化成 CONTRACT 规定的 AI 结果 dict。

    参数：
        data：模型返回解析后的字典（可为空）。
        provider：provider 名，写入结果。
        want_semantic：是否要求语义分（cfg.desc 为空时必须为 False，
            此时无论模型返回什么都强制 semantic_score=None）。

    返回：
        字段齐全的结果 dict；解析不出任何可识别字段时返回 ok=False + error。
    """
    data = data if isinstance(data, dict) else {}
    content = _coerce_score(_first_present(data, _ALIASES["content_score"]))
    semantic = _coerce_score(_first_present(data, _ALIASES["semantic_score"])) if want_semantic else None
    has_person = _coerce_bool(_first_present(data, _ALIASES["has_person"]))
    person_count = _coerce_int(_first_present(data, _ALIASES["person_count"]))
    watermark = _coerce_bool(_first_present(data, _ALIASES["watermark"]))
    scene = _coerce_str(_first_present(data, _ALIASES["scene"]))
    tags = _coerce_tags(_first_present(data, _ALIASES["tags"]))
    reason = _coerce_str(_first_present(data, _ALIASES["reason"])) or ""

    recognized = any(
        v is not None
        for v in (content, semantic, has_person, person_count, watermark, scene)
    ) or bool(tags) or bool(reason)
    if not recognized:
        return _make_result(
            provider,
            ok=False,
            error="无法从模型返回中解析出评分字段（响应可能为空、被截断或不是 JSON）",
        )
    return _make_result(
        provider,
        ok=True,
        content_score=content,
        semantic_score=semantic,
        has_person=has_person,
        person_count=person_count,
        watermark=watermark,
        scene=scene,
        tags=tags,
        reason=reason,
    )


# --------------------------------------------------------------------------- #
# 配置读取（密钥只从 cfg / 环境变量取，代码里不出现任何真实密钥）
# --------------------------------------------------------------------------- #
def _env(name: str) -> str | None:
    """读环境变量并去空白；空字符串视为未设置。"""
    value = os.environ.get(name)
    if value is None:
        return None
    return value.strip() or None


def _cfg_value(cfg: Config, name: str, default: Any = None) -> Any:
    """安全读 cfg 字段（容忍调用方传 dict / 缺字段，外部永远不炸）。"""
    if isinstance(cfg, dict):
        value = cfg.get(name, default)
    else:
        value = getattr(cfg, name, default)
    return default if value is None else value


def _openai_key(cfg: Config) -> str | None:
    """OpenAI key：优先 cfg.ai_api_key，其次环境变量 OPENAI_API_KEY。"""
    return _cfg_value(cfg, "ai_api_key", None) or _env("OPENAI_API_KEY")


def _gemini_key(cfg: Config) -> str | None:
    """Gemini key：优先 cfg.ai_api_key，其次 GEMINI_API_KEY / GOOGLE_API_KEY。"""
    return (
        _cfg_value(cfg, "ai_api_key", None)
        or _env("GEMINI_API_KEY")
        or _env("GOOGLE_API_KEY")
    )


def _timeout(cfg: Config) -> float:
    """HTTP 超时秒数（非法值回退 60s）。"""
    try:
        return max(1.0, float(_cfg_value(cfg, "ai_timeout", DEFAULT_TIMEOUT)))
    except (TypeError, ValueError):
        return DEFAULT_TIMEOUT


def _normalize_base(url: str, default: str) -> str:
    """规整 base URL：去空白、去尾部 /，缺协议时补 http://。"""
    s = (url or "").strip() or default
    if "://" not in s:
        s = "http://" + s
    return s.rstrip("/")


def _openai_endpoint(cfg: Config) -> str:
    """OpenAI 兼容 chat/completions 完整 URL。"""
    base = _normalize_base(
        _cfg_value(cfg, "ai_base_url", None) or _env("OPENAI_BASE_URL"),
        DEFAULT_OPENAI_BASE,
    )
    if base.endswith("/chat/completions"):
        return base
    return base + "/chat/completions"


def _openai_model(cfg: Config) -> str:
    """OpenAI 模型名：cfg.ai_model 优先，否则默认 gpt-4o-mini。"""
    return str(_cfg_value(cfg, "ai_model", None) or DEFAULT_OPENAI_MODEL)


def _gemini_endpoint(cfg: Config) -> str:
    """Gemini generateContent 完整 URL（key 走请求头，避免出现在 URL/错误信息里）。"""
    base = _normalize_base(
        _cfg_value(cfg, "ai_base_url", None),
        DEFAULT_GEMINI_BASE,
    )
    model = str(_cfg_value(cfg, "ai_model", None) or DEFAULT_GEMINI_MODEL)
    if model.startswith("models/"):
        model = model[len("models/"):]
    if base.endswith("/models"):
        base = base[: -len("/models")]
    return f"{base}/models/{model}:generateContent"


def _ollama_parts(cfg: Config) -> tuple[str, int]:
    """解析 ollama 的 (host, port)：cfg.ai_base_url → OLLAMA_HOST → 默认 127.0.0.1:11434。"""
    raw = (
        _cfg_value(cfg, "ai_base_url", None)
        or _env("OLLAMA_HOST")
        or DEFAULT_OLLAMA_BASE
    )
    base = _normalize_base(raw, DEFAULT_OLLAMA_BASE)
    try:
        parts = urlsplit(base)
        host = parts.hostname or "127.0.0.1"
        port = parts.port or 11434
    except ValueError:
        host, port = "127.0.0.1", 11434
    if host in ("0.0.0.0", "::", "[::]"):
        host = "127.0.0.1"
    return host, int(port)


def _ollama_base(cfg: Config) -> str:
    """ollama HTTP base（保持用户给的路径前缀，只去掉尾部 /）。"""
    return _normalize_base(
        _cfg_value(cfg, "ai_base_url", None) or _env("OLLAMA_HOST"),
        DEFAULT_OLLAMA_BASE,
    )


def _ollama_model(cfg: Config) -> str:
    """Ollama 模型名：cfg.ai_model 优先，否则默认 qwen2.5vl:7b。"""
    return str(_cfg_value(cfg, "ai_model", None) or DEFAULT_OLLAMA_MODEL)


def _ollama_reachable(cfg: Config | None = None, timeout: float = OLLAMA_PROBE_TIMEOUT) -> bool:
    """探测 ollama 端口是否可连接（TCP connect，超时 0.5s，不抛出）。"""
    host, port = _ollama_parts(cfg) if cfg is not None else ("127.0.0.1", 11434)
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


# --------------------------------------------------------------------------- #
# HTTP 与图片编码
# --------------------------------------------------------------------------- #
def _decode_json_response(raw: str) -> dict[str, Any]:
    """把 HTTP 响应文本解码成 dict；非 JSON / 服务端 error 字段会抛异常。"""
    try:
        data = json.loads(raw)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"响应不是合法 JSON: {raw[:150]!r}") from exc
    if not isinstance(data, dict):
        raise ValueError("响应 JSON 顶层不是对象")
    err = data.get("error")
    if err:
        raise RuntimeError(f"服务端返回错误: {str(err)[:200]}")
    return data


def _post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str] | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    retries: int = MAX_RETRIES,
) -> dict[str, Any]:
    """POST JSON 并解析 JSON 响应；失败按 1s/2s 指数退避重试 ``retries`` 次。

    参数：
        url：完整请求地址。
        payload：将被 json.dumps 的请求体。
        headers：额外请求头（Authorization / Content-Type 等）。
        timeout：urlopen 超时秒数。
        retries：初始请求之外的额外重试次数（默认 2）。

    返回：
        解析后的响应 dict（服务端 error 字段会转成异常）。

    异常：
        所有网络/HTTP/JSON 错误在重试耗尽后抛出最后一次异常，由 provider 层
        转成软降级结果。
    """
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    merged: dict[str, str] = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "autopick/0.1 (+urllib)",
    }
    if headers:
        merged.update(headers)

    last_exc: BaseException | None = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, data=body, headers=merged, method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            return _decode_json_response(raw)
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:300]
            except Exception:  # noqa: BLE001 - 读错误体失败不影响重试
                detail = ""
            last_exc = RuntimeError(f"HTTP {exc.code}: {detail or exc.reason}")
        except urllib.error.URLError as exc:
            last_exc = RuntimeError(f"网络错误: {exc.reason}")
        except (TimeoutError, socket.timeout) as exc:  # noqa: UP041 - 兼容旧名
            last_exc = RuntimeError(f"请求超时（{timeout:.0f}s）: {exc}")
        except Exception as exc:  # noqa: BLE001 - 响应解析等异常也重试
            last_exc = exc
        if attempt < retries:
            delay = RETRY_BACKOFF[min(attempt, len(RETRY_BACKOFF) - 1)]
            log.debug(
                "AI 请求失败（第 %d/%d 次）：%s，%.1fs 后重试",
                attempt + 1, retries + 1, _clean_error(last_exc or RuntimeError("unknown")), delay,
            )
            time.sleep(delay)
    raise last_exc or RuntimeError("AI 请求失败（未知原因）")


def _encode_image(path: str, max_side: int = AI_IMAGE_MAX_SIDE) -> tuple[str, str]:
    """把图片解码并转成 (base64 字符串, mime 类型)，统一用 JPEG 控制体积。

    参数：
        path：图片绝对路径。
        max_side：传给模型的长边像素上限。

    返回：
        (base64 文本, 'image/jpeg')。

    异常：
        文件不存在 / 解码失败时抛出，由 provider 层转成软降级结果。
    """
    loaded = load_image(path, max_side=max(64, int(max_side)))
    buf = io.BytesIO()
    loaded.image.save(buf, format="JPEG", quality=AI_JPEG_QUALITY)
    return base64.b64encode(buf.getvalue()).decode("ascii"), "image/jpeg"


def _ai_image_side(cfg: Config) -> int:
    """AI 请求用图长边：取 cfg.analyze_max_side 与 768 的较小值（下限 256）。"""
    try:
        side = int(_cfg_value(cfg, "analyze_max_side", AI_IMAGE_MAX_SIDE))
    except (TypeError, ValueError):
        side = AI_IMAGE_MAX_SIDE
    return max(256, min(side, AI_IMAGE_MAX_SIDE))


# --------------------------------------------------------------------------- #
# 响应文本提取（不同 provider 的 JSON 结构不同）
# --------------------------------------------------------------------------- #
def _extract_openai_text(data: dict[str, Any]) -> str:
    """从 OpenAI 兼容 chat/completions 响应里取出 assistant 文本。"""
    choices = data.get("choices")
    if not choices or not isinstance(choices, list):
        raise ValueError("响应缺少 choices")
    message = choices[0].get("message") or {}
    content = message.get("content")
    if isinstance(content, list):  # 少数端点返回 parts 数组
        chunks: list[str] = []
        for part in content:
            if isinstance(part, str):
                chunks.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                chunks.append(part["text"])
        content = "".join(chunks)
    if not isinstance(content, str) or not content.strip():
        raise ValueError("模型返回内容为空")
    return content


def _extract_gemini_text(data: dict[str, Any]) -> str:
    """从 Gemini generateContent 响应里取出候选文本。"""
    candidates = data.get("candidates")
    if not candidates or not isinstance(candidates, list):
        feedback = data.get("promptFeedback") or {}
        reason = feedback.get("blockReason") or "unknown"
        raise ValueError(f"响应缺少 candidates（可能被安全策略拦截：{reason}）")
    content = candidates[0].get("content") or {}
    parts = content.get("parts") or []
    texts = [
        p.get("text") for p in parts
        if isinstance(p, dict) and isinstance(p.get("text"), str)
    ]
    text = "".join(texts).strip()
    if not text:
        raise ValueError("模型返回内容为空")
    return text


def _extract_ollama_text(data: dict[str, Any]) -> str:
    """从 Ollama /api/chat 响应里取出 assistant 文本。"""
    message = data.get("message") or {}
    text = message.get("content") or data.get("response") or ""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("模型返回内容为空")
    return text


# --------------------------------------------------------------------------- #
# Provider 实现
# --------------------------------------------------------------------------- #
class AiProvider:
    """视觉 AI provider 抽象基类：把一张图转成 CONTRACT 规定的 ai 结果 dict。"""

    name: str = "abstract"

    def analyze(self, record: ImageRecord, cfg: Config) -> dict[str, Any]:
        """分析单张图并返回结果 dict（失败必须软降级，不允许抛异常）。"""
        raise NotImplementedError

    def __repr__(self) -> str:  # pragma: no cover - 仅调试用
        return f"<{type(self).__name__} name={self.name!r}>"


class MockProvider(AiProvider):
    """离线 mock provider：按文件名 SHA-256 生成稳定伪结果，**绝不联网**。

    同一文件名（以及同一 desc）每次得到的分数完全一致，便于测试与演示。
    """

    name = "mock"

    def analyze(self, record: ImageRecord, cfg: Config) -> dict[str, Any]:
        """返回稳定伪结果：ok=True，content_score 在 0-100，字段齐全。"""
        key = (record.name or os.path.basename(record.path or "") or "image").strip().lower()
        seed = int(hashlib.sha256(key.encode("utf-8", errors="replace")).hexdigest()[:16], 16)

        content = 40.0 + float(seed % 56)          # 40-95
        has_person = ((seed >> 8) & 1) == 0
        person_count = 0 if not has_person else 1 + int((seed >> 9) % 4)  # 0 或 1-4
        watermark = ((seed >> 12) % 10) == 0
        scene = _MOCK_SCENES[seed % len(_MOCK_SCENES)]
        start = (seed >> 4) % len(_MOCK_TAGS)
        tags = [
            _MOCK_TAGS[(start + i) % len(_MOCK_TAGS)]
            for i in range(2 + int((seed >> 6) % 3))   # 2-4 个标签
        ]
        if watermark:
            content = max(0.0, content - 8.0)          # 有水印扣一点分，更贴近真实
        content = round(content, 2)
        semantic = None
        desc = _cfg_value(cfg, "desc", None)
        if desc:
            semantic = round(40.0 + float((seed >> 20) % 56), 2)  # 40-95

        parts = [f"mock 伪结果：{scene}，画面{'有' if watermark else '无'}水印"]
        parts.append(f"{'有' if has_person else '无'}人物（{person_count} 人）")
        if desc:
            parts.append(f"与目标描述“{desc}”的匹配度为伪随机值")
        return _make_result(
            self.name,
            ok=True,
            content_score=content,
            semantic_score=semantic,
            has_person=has_person,
            person_count=person_count,
            watermark=watermark,
            scene=scene,
            tags=tags,
            reason="；".join(parts),
        )


class _RemoteProvider(AiProvider):
    """联网 provider 的公共外壳：读图 → 编码 → 请求 → 解析 → 归一化（全程软降级）。"""

    name = "remote"

    def analyze(self, record: ImageRecord, cfg: Config) -> dict[str, Any]:
        """单图分析：任何异常都收敛成 ok=False 的结果，绝不向上抛。"""
        path = record.path or ""
        if not path or not os.path.isfile(path):
            return _make_result(self.name, ok=False, error=f"图片不存在: {path}")
        try:
            b64, mime = _encode_image(path, _ai_image_side(cfg))
        except Exception as exc:  # noqa: BLE001 - 解码失败不能阻断整批
            return _make_result(self.name, ok=False, error=f"读取图片失败: {_clean_error(exc)}")

        prompt = build_prompt(_cfg_value(cfg, "desc", None))
        try:
            text = self._call(prompt, b64, mime, cfg)
        except Exception as exc:  # noqa: BLE001 - 网络/HTTP 错误软降级
            return _make_result(self.name, ok=False, error=_clean_error(exc))

        data = _parse_ai_json(text)
        if not data:
            return _make_result(
                self.name,
                ok=False,
                error="模型返回无法解析为 JSON（可能被截断或格式不符）",
            )
        return _normalize_result(data, self.name, want_semantic=bool(_cfg_value(cfg, "desc", None)))

    def _call(self, prompt: str, b64: str, mime: str, cfg: Config) -> str:
        """发起真实请求并返回模型文本（子类实现）。"""
        raise NotImplementedError


class OpenAIProvider(_RemoteProvider):
    """OpenAI 兼容 provider（gpt-4o-mini 等 vision 模型，image_url data URI）。"""

    name = "openai"

    def _call(self, prompt: str, b64: str, mime: str, cfg: Config) -> str:
        """POST /chat/completions，返回 assistant 文本。"""
        key = _openai_key(cfg)
        if not key:
            raise RuntimeError("未配置 OPENAI_API_KEY（或 cfg.ai_api_key）")
        payload: dict[str, Any] = {
            "model": _openai_model(cfg),
            "temperature": 0,
            "max_tokens": 500,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime};base64,{b64}", "detail": "low"},
                        },
                    ],
                }
            ],
        }
        data = _post_json(
            _openai_endpoint(cfg),
            payload,
            headers={"Authorization": f"Bearer {key}"},
            timeout=_timeout(cfg),
        )
        return _extract_openai_text(data)


class GeminiProvider(_RemoteProvider):
    """Google Gemini provider（v1beta generateContent，inlineData 传图）。"""

    name = "gemini"

    def _call(self, prompt: str, b64: str, mime: str, cfg: Config) -> str:
        """POST generateContent，返回候选文本。"""
        key = _gemini_key(cfg)
        if not key:
            raise RuntimeError("未配置 GEMINI_API_KEY / GOOGLE_API_KEY（或 cfg.ai_api_key）")
        payload: dict[str, Any] = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": mime, "data": b64}},
                    ],
                }
            ],
            "generationConfig": {
                "temperature": 0,
                "maxOutputTokens": 500,
                "responseMimeType": "application/json",
            },
        }
        data = _post_json(
            _gemini_endpoint(cfg),
            payload,
            headers={"x-goog-api-key": key},
            timeout=_timeout(cfg),
        )
        return _extract_gemini_text(data)


class OllamaProvider(_RemoteProvider):
    """本地 Ollama provider（/api/chat，images 字段传 base64）。"""

    name = "ollama"

    def _call(self, prompt: str, b64: str, mime: str, cfg: Config) -> str:
        """POST /api/chat，返回 message.content。"""
        payload: dict[str, Any] = {
            "model": _ollama_model(cfg),
            "messages": [
                {"role": "user", "content": prompt, "images": [b64]},
            ],
            "stream": False,
            "format": "json",
            "options": {"temperature": 0},
        }
        data = _post_json(
            _ollama_base(cfg) + "/api/chat",
            payload,
            timeout=_timeout(cfg),
        )
        return _extract_ollama_text(data)


# --------------------------------------------------------------------------- #
# 可用性探测与构造
# --------------------------------------------------------------------------- #
def provider_available(cfg: Config) -> str | None:
    """返回当前可用的 provider 名；没有可用通道返回 None（离线模式）。

    规则（CONTRACT 3.5）：
        - ``off``：直接 None；
        - ``mock``：返回 ``'mock'``（不联网）；
        - ``openai``：有 OPENAI_API_KEY（或 cfg.ai_api_key）才返回；
        - ``gemini``：有 GEMINI_API_KEY / GOOGLE_API_KEY（或 cfg.ai_api_key）才返回；
        - ``ollama``：探测 127.0.0.1:11434（connect 超时 0.5s）通才返回；
        - ``auto``：依次探测 openai → gemini → ollama，都没有返回 None；
        - 未知取值：按离线处理返回 None。
    """
    mode = str(_cfg_value(cfg, "ai_provider", "auto")).strip().lower()
    if mode in ("off", "none", "disable", "disabled"):
        return None
    if mode == "mock":
        return "mock"
    if mode == "openai":
        return "openai" if _openai_key(cfg) else None
    if mode == "gemini":
        return "gemini" if _gemini_key(cfg) else None
    if mode == "ollama":
        return "ollama" if _ollama_reachable(cfg) else None
    if mode == "auto":
        if _openai_key(cfg):
            return "openai"
        if _gemini_key(cfg):
            return "gemini"
        if _ollama_reachable(cfg):
            return "ollama"
        return None
    log.debug("未知 ai_provider=%r，按离线处理", mode)
    return None


def build_provider(cfg: Config) -> AiProvider | None:
    """按 cfg 构造 provider 实例；当前环境没有可用通道时返回 None。

    返回：
        MockProvider / OpenAIProvider / GeminiProvider / OllamaProvider 之一，
        或 None（离线，调用方应把 record.ai 置为 None）。
    """
    name = provider_available(cfg)
    if not name:
        return None
    if name == "mock":
        return MockProvider()
    if name == "openai":
        return OpenAIProvider()
    if name == "gemini":
        return GeminiProvider()
    if name == "ollama":
        return OllamaProvider()
    return None


# --------------------------------------------------------------------------- #
# 并发批处理主入口
# --------------------------------------------------------------------------- #
def _safe_analyze(provider: AiProvider, record: ImageRecord, cfg: Config) -> dict[str, Any]:
    """单图分析的兜底包装：任何异常都转成 ok=False 的结果。"""
    try:
        result = provider.analyze(record, cfg)
    except Exception as exc:  # noqa: BLE001 - provider 崩溃不能影响主流程
        return _make_result(provider.name, ok=False, error=f"AI 分析异常: {_clean_error(exc)}")
    if not isinstance(result, dict):
        return _make_result(provider.name, ok=False, error="provider 返回了非法结果类型")
    return result


def analyze_records(
    records: list[ImageRecord],
    cfg: Config,
    progress: Callable[[int, int], None] | None = None,
) -> None:
    """对 records 并发做 AI 打分，结果写入 ``record.ai``（dict）。

    行为约定（CONTRACT 3.5）：
        - AI 不可用 / 关闭时：**所有** record.ai = None，不报错；
        - 坏图（record.error 非空）跳过，record.ai = None；
        - 每张图独立请求，并发数 = cfg.ai_concurrency，单图失败只写
          ``{'ok': False, 'error': ...}``，绝不中断整批；
        - ``progress(done, total)`` 可选回调，每完成一张调用一次（回调异常被吞掉）。

    返回：
        无（就地修改 records）。
    """
    records = list(records or [])
    if not records:
        return

    try:
        provider = build_provider(cfg)
    except Exception as exc:  # noqa: BLE001 - 探测失败按不可用处理
        log.warning("AI provider 构造失败，离线处理：%s", _clean_error(exc))
        provider = None

    if provider is None:
        for rec in records:
            rec.ai = None
        return

    candidates = [rec for rec in records if not getattr(rec, "error", None)]
    for rec in records:
        if getattr(rec, "error", None):
            rec.ai = None
    total = len(candidates)
    if total == 0:
        return

    try:
        workers = int(_cfg_value(cfg, "ai_concurrency", 4))
    except (TypeError, ValueError):
        workers = 4
    workers = max(1, min(workers, total))

    done = 0
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(_safe_analyze, provider, rec, cfg): rec
            for rec in candidates
        }
        for future in as_completed(futures):
            rec = futures[future]
            try:
                rec.ai = future.result()
            except Exception as exc:  # noqa: BLE001 - 线程内未捕获异常兜底
                rec.ai = _make_result(
                    provider.name,
                    ok=False,
                    error=f"AI 分析异常: {_clean_error(exc)}",
                )
            done += 1
            if progress is not None:
                try:
                    progress(done, total)
                except Exception as exc:  # noqa: BLE001 - 进度回调异常不能影响结果
                    log.debug("AI progress 回调异常（已忽略）：%s", _clean_error(exc))

    log.info("AI 分析完成：provider=%s，共 %d 张", provider.name, total)
