# -*- coding: utf-8 -*-
"""ai.py 的单元测试（不使用 pytest，由 tests/run_tests.py 发现并执行）。

覆盖点（CONTRACT 3.5 / 测试要求）：
    - mock provider 端到端：analyze_records 后字段齐全、ok=True、分数 0-100；
    - provider_available：'off' -> None，'mock' -> 'mock'，无 key 的 openai/gemini -> None；
    - 坏 JSON 解析不崩（markdown fence / 垃圾文本 / 半截 JSON 三种）；
    - 没给 desc 时 semantic_score 必须为 None，提示词里也不要求语义打分；
    - 不依赖真实 API key；测试期间 monkeypatch 掉网络入口，保证不发起真实请求。
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import sys
import tempfile
import urllib.error
import urllib.request

# 兼容两种运行方式：`python tests/run_tests.py ai`（推荐）与直接导入
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTS_DIR = os.path.join(ROOT, "tests")
for _p in (ROOT, TESTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fixtures  # noqa: E402 - 需要在 sys.path 之后导入

from autopick import ai  # noqa: E402
from autopick.config import Config  # noqa: E402
from autopick.models import ImageRecord  # noqa: E402

# 会影响到 provider 探测的环境变量（测试里临时清空，保证与机器状态无关）
_ENV_KEYS = (
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "OLLAMA_HOST",
)


# --------------------------------------------------------------------------- #
# 测试辅助
# --------------------------------------------------------------------------- #
class _CleanEnv:
    """临时清空 AI 相关环境变量，退出时原样恢复（不依赖本机是否配置 key）。"""

    def __init__(self) -> None:
        self._saved: dict[str, str] = {}

    def __enter__(self) -> "_CleanEnv":
        self._saved = {}
        for key in _ENV_KEYS:
            value = os.environ.pop(key, None)
            if value is not None:
                self._saved[key] = value
        return self

    def __exit__(self, *exc: object) -> None:
        for key, value in self._saved.items():
            os.environ[key] = value


class _NoNetwork:
    """测试期间禁用真实网络：urlopen / socket.create_connection 一律抛断言错误。"""

    def __enter__(self) -> "_NoNetwork":
        self._orig_urlopen = urllib.request.urlopen
        self._orig_connect = socket.create_connection

        def _boom_urlopen(*args: object, **kwargs: object) -> object:
            raise AssertionError("测试中禁止发起真实网络请求（urlopen 被调用）")

        def _boom_connect(*args: object, **kwargs: object) -> object:
            raise AssertionError("测试中禁止发起真实网络连接（socket.create_connection 被调用）")

        urllib.request.urlopen = _boom_urlopen  # type: ignore[assignment]
        socket.create_connection = _boom_connect  # type: ignore[assignment]
        return self

    def __exit__(self, *exc: object) -> None:
        urllib.request.urlopen = self._orig_urlopen  # type: ignore[assignment]
        socket.create_connection = self._orig_connect  # type: ignore[assignment]


def _make_tmpdir() -> str:
    """建一个临时目录，调用方负责在 finally 里 shutil.rmtree 清理。"""
    return tempfile.mkdtemp(prefix="autopick_ai_test_")


def _write_fixture_images(tmpdir: str) -> list[str]:
    """用 tests/fixtures.py 的合成图落盘，返回绝对路径列表（不依赖用户真实图片）。"""
    images = {
        "checker.png": fixtures.make_checker(256, cell=8),
        "scene_center.png": fixtures.make_subject_at(256, 0.5, 0.5),
        "scene_thirds.png": fixtures.make_subject_at(256, 1.0 / 3.0, 1.0 / 3.0),
        "blurred.png": fixtures.make_blurred(fixtures.make_checker(256, cell=8), radius=4.0),
    }
    paths: list[str] = []
    for name, img in images.items():
        paths.append(fixtures.write(img, os.path.join(tmpdir, name)))
    return paths


def _make_records(paths: list[str]) -> list[ImageRecord]:
    """构造假的 ImageRecord（只填 AI 阶段需要的 path/rel/name）。"""
    return [
        ImageRecord(path=p, rel=os.path.basename(p), name=os.path.basename(p))
        for p in paths
    ]


def _mock_cfg(desc: str | None = None) -> Config:
    """mock provider 的测试配置（不联网）。"""
    cfg = Config()
    cfg.ai_provider = "mock"
    cfg.ai_concurrency = 3
    cfg.desc = desc
    return cfg


# --------------------------------------------------------------------------- #
# 1) provider_available / build_provider
# --------------------------------------------------------------------------- #
def test_provider_available_off_and_mock() -> None:
    """provider_available：off 必须 None，mock 必须 'mock'（CONTRACT 测试要求）。"""
    cfg_off = Config()
    cfg_off.ai_provider = "off"
    assert ai.provider_available(cfg_off) is None

    cfg_mock = Config()
    cfg_mock.ai_provider = "mock"
    assert ai.provider_available(cfg_mock) == "mock"

    # 未知取值按离线处理，不能抛异常
    cfg_unknown = Config()
    cfg_unknown.ai_provider = "skynet"
    assert ai.provider_available(cfg_unknown) is None


def test_provider_available_without_credentials() -> None:
    """没有 API key 时 openai / gemini 必须返回 None，且不发起任何网络请求。"""
    with _CleanEnv(), _NoNetwork():
        cfg_openai = Config()
        cfg_openai.ai_provider = "openai"
        assert ai.provider_available(cfg_openai) is None

        cfg_gemini = Config()
        cfg_gemini.ai_provider = "gemini"
        assert ai.provider_available(cfg_gemini) is None

        # cfg.ai_api_key 提供了通用 key 时，显式 provider 才可用
        cfg_key = Config()
        cfg_key.ai_provider = "openai"
        cfg_key.ai_api_key = "test-key-not-real"  # 仅字符串，测试不会真的请求
        assert ai.provider_available(cfg_key) == "openai"


def test_build_provider_off_and_mock() -> None:
    """build_provider：off -> None；mock -> 名字为 mock 的 provider 实例。"""
    cfg_off = Config()
    cfg_off.ai_provider = "off"
    assert ai.build_provider(cfg_off) is None

    provider = ai.build_provider(_mock_cfg())
    assert provider is not None
    assert provider.name == "mock"


# --------------------------------------------------------------------------- #
# 2) 坏 JSON / 噪声解析（测试要求三种：markdown fence、垃圾文本、半截 JSON）
# --------------------------------------------------------------------------- #
def test_parse_ai_json_markdown_fence() -> None:
    """带 ```json 围栏与前后噪声的响应能正确解析出字段。"""
    text = (
        "好的，下面是结果：\n"
        "```json\n"
        '{"content_score": 88, "semantic_score": 66, "has_person": true, '
        '"person_count": 2, "watermark": false, "scene": "户外/草地", '
        '"tags": ["人像", "旅行"], "reason": "主体清楚"}\n'
        "```\n"
        "希望对你有帮助。"
    )
    data = ai._parse_ai_json(text)
    assert isinstance(data, dict)
    assert data.get("content_score") == 88
    assert data.get("has_person") is True
    assert data.get("tags") == ["人像", "旅行"]

    result = ai._normalize_result(data, "openai", want_semantic=True)
    assert result["ok"] is True
    assert result["content_score"] == 88.0
    assert result["semantic_score"] == 66.0
    assert result["person_count"] == 2
    assert result["provider"] == "openai"


def test_parse_ai_json_garbage_text() -> None:
    """纯垃圾文本 / 空响应不能崩，返回空 dict。"""
    for text in (
        "抱歉，我无法识别这张图片。",
        "HTTP 500 Internal Server Error",
        "",
        None,
        "{}",
    ):
        data = ai._parse_ai_json(text)  # type: ignore[arg-type]
        assert isinstance(data, dict), f"输入 {text!r} 应返回 dict"

    # 解析不出字段 -> 归一化为 ok=False（软降级，不抛异常）
    result = ai._normalize_result(ai._parse_ai_json("垃圾文本"), "openai", want_semantic=False)
    assert result["ok"] is False
    assert result["error"]
    assert set(ai.AI_RESULT_FIELDS) <= set(result)


def test_parse_ai_json_truncated_json() -> None:
    """半截 JSON 不能崩；能解析出半截字段时也要容错归一化。"""
    truncated = '{"content_score": 80, "tags": ["a", "b"]'
    data = ai._parse_ai_json(truncated)
    assert isinstance(data, dict)  # 内容可能为空，但绝不能抛异常

    # 半截 JSON 若带完整字段（只多一个尾逗号外的噪声），仍应容错
    partial = '{"content_score": 71, "has_person": false}'
    data2 = ai._parse_ai_json(partial)
    assert data2.get("content_score") == 71
    result = ai._normalize_result(data2, "mock", want_semantic=False)
    assert result["ok"] is True
    assert result["content_score"] == 71.0


def test_build_prompt_semantic_toggle() -> None:
    """没给 desc 时提示词不要求 semantic_score；给了 desc 才要求。"""
    prompt_no_desc = ai.build_prompt(None)
    assert "semantic_score" not in prompt_no_desc
    assert "content_score" in prompt_no_desc

    prompt_desc = ai.build_prompt("户外草地上的小孩")
    assert "semantic_score" in prompt_desc
    assert "户外草地上的小孩" in prompt_desc


# --------------------------------------------------------------------------- #
# 3) mock provider 端到端（不联网）
# --------------------------------------------------------------------------- #
def test_mock_analyze_records_fields_and_ranges() -> None:
    """mock 跑 analyze_records：每张 ok=True、分数 0-100、has_person/scene/tags 存在。"""
    tmpdir = _make_tmpdir()
    try:
        records = _make_records(_write_fixture_images(tmpdir))
        cfg = _mock_cfg(desc=None)
        done_calls: list[int] = []

        with _CleanEnv(), _NoNetwork():
            ai.analyze_records(records, cfg, progress=lambda done, total: done_calls.append(done))

        assert done_calls == list(range(1, len(records) + 1)), done_calls
        for rec in records:
            assert isinstance(rec.ai, dict), f"{rec.name} 没有 AI 结果"
            result = rec.ai
            assert set(ai.AI_RESULT_FIELDS) <= set(result), "AI 结果字段不齐全"
            assert result["ok"] is True, result
            assert result["provider"] == "mock"
            assert result["error"] is None
            assert isinstance(result["content_score"], float)
            assert 0.0 <= result["content_score"] <= 100.0
            # 没给 desc，语义分必须 None
            assert result["semantic_score"] is None
            assert isinstance(result["has_person"], bool)
            assert isinstance(result["scene"], str) and result["scene"]
            assert isinstance(result["tags"], list) and result["tags"]
            assert isinstance(result["reason"], str) and result["reason"]
            if result["has_person"]:
                assert isinstance(result["person_count"], int) and result["person_count"] >= 1
            else:
                assert result["person_count"] == 0
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_mock_analyze_records_with_desc_gives_semantic_score() -> None:
    """cfg.desc 存在时 mock 也返回 0-100 的 semantic_score。"""
    tmpdir = _make_tmpdir()
    try:
        records = _make_records(_write_fixture_images(tmpdir))
        cfg = _mock_cfg(desc="户外草地上的小孩")
        with _CleanEnv(), _NoNetwork():
            ai.analyze_records(records, cfg)
        for rec in records:
            assert rec.ai is not None and rec.ai["ok"] is True
            score = rec.ai["semantic_score"]
            assert isinstance(score, float)
            assert 0.0 <= score <= 100.0
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_mock_result_is_stable() -> None:
    """同一文件名两次分析结果完全一致（可复现），不同文件名可不同。"""
    tmpdir = _make_tmpdir()
    try:
        paths = _write_fixture_images(tmpdir)
        first = _make_records(paths)
        second = _make_records(paths)
        cfg = _mock_cfg(desc=None)
        with _CleanEnv(), _NoNetwork():
            ai.analyze_records(first, cfg)
            ai.analyze_records(second, cfg)
        for rec_a, rec_b in zip(first, second):
            assert rec_a.ai == rec_b.ai, f"{rec_a.name} 的 mock 结果不稳定"
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_analyze_records_unavailable_sets_none() -> None:
    """AI 关闭 / 不可用时，全部 record.ai = None 且不抛异常。"""
    tmpdir = _make_tmpdir()
    try:
        records = _make_records(_write_fixture_images(tmpdir))
        cfg = Config()
        cfg.ai_provider = "off"
        with _CleanEnv():
            ai.analyze_records(records, cfg)
        for rec in records:
            assert rec.ai is None
            assert rec.tech is None  # 不碰别人的字段
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_analyze_records_skips_bad_images() -> None:
    """坏图（record.error 非空）跳过 AI，只保留 None；好图正常出结果。"""
    tmpdir = _make_tmpdir()
    try:
        paths = _write_fixture_images(tmpdir)
        records = _make_records(paths)
        bad = ImageRecord(path=os.path.join(tmpdir, "missing.png"), name="missing.png",
                          rel="missing.png", error="解码失败: 文件损坏")
        records.append(bad)
        with _CleanEnv(), _NoNetwork():
            ai.analyze_records(records, _mock_cfg())
        assert bad.ai is None
        for rec in records[:-1]:
            assert rec.ai is not None and rec.ai["ok"] is True
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_analyze_records_empty_list() -> None:
    """空列表 / None 输入不能崩。"""
    ai.analyze_records([], _mock_cfg())
    ai.analyze_records(None, _mock_cfg())  # type: ignore[arg-type]


def test_mock_never_touches_network() -> None:
    """mock provider 全链路不触发 urllib / socket（网络入口被打桩成抛错）。"""
    tmpdir = _make_tmpdir()
    try:
        records = _make_records(_write_fixture_images(tmpdir))
        with _CleanEnv(), _NoNetwork():
            ai.analyze_records(records, _mock_cfg(desc="测试描述"))
        assert all(rec.ai is not None and rec.ai["ok"] for rec in records)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


# --------------------------------------------------------------------------- #
# 4) 真实 provider 的软降级与重试（全部打桩，不发起真实网络请求）
# --------------------------------------------------------------------------- #
class _FakeResponse:
    """极简 urlopen 返回值替身：只提供 read() 与上下文管理器接口。"""

    def __init__(self, payload: dict[str, object]) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *exc: object) -> bool:
        return False


def _openai_cfg(desc: str | None = None) -> Config:
    """构造显式 openai provider 配置；key 为假字符串，测试里网络入口均被打桩。"""
    cfg = Config()
    cfg.ai_provider = "openai"
    cfg.ai_api_key = "test-key-not-real"
    cfg.desc = desc
    return cfg


def test_post_json_retries_with_backoff_then_raises() -> None:
    """网络失败时 _post_json 重试 2 次（1s/2s 退避）后抛出，交给 provider 软降级。"""
    import time

    attempts: list[int] = []
    sleeps: list[float] = []

    def _fake_urlopen(*args: object, **kwargs: object) -> object:
        attempts.append(1)
        raise urllib.error.URLError("模拟断网")

    orig_urlopen = urllib.request.urlopen
    orig_sleep = time.sleep
    raised: BaseException | None = None
    try:
        urllib.request.urlopen = _fake_urlopen  # type: ignore[assignment]
        time.sleep = lambda sec: sleeps.append(float(sec))  # type: ignore[assignment]
        try:
            ai._post_json("http://127.0.0.1:9/unreachable", {"ping": 1}, timeout=0.1)
        except BaseException as exc:  # noqa: BLE001 - 测试要断言异常类型
            raised = exc
    finally:
        urllib.request.urlopen = orig_urlopen  # type: ignore[assignment]
        time.sleep = orig_sleep  # type: ignore[assignment]

    assert raised is not None, "_post_json 应在重试耗尽后抛出异常"
    assert len(attempts) == 3, f"应请求 3 次（首次 + 重试 2 次），实际 {len(attempts)}"
    assert sleeps == [1.0, 2.0], f"退避应为 1s/2s，实际 {sleeps}"


def test_post_json_success_no_retry() -> None:
    """urlopen 返回合法 JSON 时只请求一次，且正确解析。"""
    attempts: list[int] = []
    payload = {"choices": [{"message": {"content": "ok"}}]}

    def _fake_urlopen(*args: object, **kwargs: object) -> _FakeResponse:
        attempts.append(1)
        return _FakeResponse(payload)

    orig_urlopen = urllib.request.urlopen
    try:
        urllib.request.urlopen = _fake_urlopen  # type: ignore[assignment]
        data = ai._post_json("http://127.0.0.1:9/fake", {"ping": 1}, timeout=0.1)
    finally:
        urllib.request.urlopen = orig_urlopen  # type: ignore[assignment]
    assert data == payload
    assert len(attempts) == 1


def test_provider_network_error_soft_degrades() -> None:
    """真实 provider 遇到网络错误时必须写 ok=False 结果，不能抛异常。"""
    tmpdir = _make_tmpdir()
    try:
        records = _make_records(_write_fixture_images(tmpdir))
        cfg = _openai_cfg(desc=None)

        def _boom(*args: object, **kwargs: object) -> dict[str, object]:
            raise RuntimeError("网络错误: 连接被拒绝")

        orig_post = ai._post_json
        try:
            ai._post_json = _boom  # type: ignore[assignment]
            with _CleanEnv(), _NoNetwork():
                ai.analyze_records(records, cfg)
        finally:
            ai._post_json = orig_post  # type: ignore[assignment]

        for rec in records:
            assert rec.ai is not None
            assert rec.ai["ok"] is False, rec.ai
            assert "网络错误" in (rec.ai["error"] or ""), rec.ai
            assert rec.ai["provider"] == "openai"
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_provider_bad_json_soft_degrades() -> None:
    """模型返回垃圾文本/截断 JSON 时必须软降级为 ok=False，不能抛异常。"""
    tmpdir = _make_tmpdir()
    try:
        records = _make_records(_write_fixture_images(tmpdir))
        cfg = _openai_cfg(desc="户外草地")

        def _fake_post(*args: object, **kwargs: object) -> dict[str, object]:
            return {"choices": [{"message": {"content": "抱歉，我无法识别这张图片。"}}]}

        orig_post = ai._post_json
        try:
            ai._post_json = _fake_post  # type: ignore[assignment]
            with _CleanEnv(), _NoNetwork():
                ai.analyze_records(records, cfg)
        finally:
            ai._post_json = orig_post  # type: ignore[assignment]

        for rec in records:
            assert rec.ai is not None
            assert rec.ai["ok"] is False, rec.ai
            assert rec.ai["error"], "软降级必须带 error 说明"
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
