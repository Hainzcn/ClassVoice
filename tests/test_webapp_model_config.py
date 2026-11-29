"""网页端「模型配置面板」的测试：配置拼装、密钥安全、思考强度字段映射。

密钥安全是这里的第一等公民。三条硬约束：

    1. 界面密钥**只能**进环境变量，不能出现在任何覆盖项/配置/产物里；
    2. 缺密钥时真 provider 必须**立即报错**，不能静默降级成 mock；
    3. 产物目录里逐字节搜不到密钥（含 config_used.json / metrics.json / 日志）。

思考强度部分只测"发出去的请求体长什么样"，不联网。
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.app.webapp import (  # noqa: E402
    UI_KEY_ENV,
    _fail_fast_on_missing_key,
    build_model_overrides,
    clear_ui_key,
    describe_model_config,
    stage_ui_key,
)
from src.config import load_config  # noqa: E402
from src.semantic.providers import (  # noqa: E402
    OpenAICompatProvider,
    ProviderError,
    resolve_reasoning_style,
)

FAKE_KEY = "sk-fake-0123456789-should-never-appear-in-files"


def model_cfg(**kw) -> dict:
    base = {
        "enabled": True,
        "provider": "openai_compatible",
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-chat",
        "api_key": FAKE_KEY,
        "effort": "medium",
        "style": "auto",
        "budget": 0,
        "first_pass": True,
        "second_pass": True,
        "auto_apply": 0.8,
    }
    base.update(kw)
    return base


# --------------------------------------------------------------------------- #
# 配置拼装
# --------------------------------------------------------------------------- #
def test_overrides_cover_panel_fields_and_never_carry_key():
    overrides = build_model_overrides(model_cfg())
    joined = "\n".join(overrides)
    assert "semantic.enabled=true" in overrides
    assert "semantic.provider=openai_compatible" in overrides
    assert 'semantic.base_url="https://api.deepseek.com/v1"' in overrides
    assert 'semantic.model="deepseek-chat"' in overrides
    assert 'semantic.reasoning_effort="medium"' in overrides
    assert "semantic.reasoning_style=auto" in overrides
    assert "semantic.auto_apply_threshold=0.8" in overrides
    # 密钥绝不能进入配置覆盖项
    assert FAKE_KEY not in joined
    assert not any(k.startswith("semantic.api_key") for k in overrides)


def test_blank_fields_fall_back_to_yaml_defaults():
    overrides = build_model_overrides({"enabled": False, "provider": "",
                                       "base_url": "", "model": ""})
    assert "semantic.enabled=false" in overrides
    assert not any(o.startswith("semantic.base_url=") for o in overrides)
    assert not any(o.startswith("semantic.model=") for o in overrides)


def test_numeric_looking_model_name_stays_string():
    overrides = build_model_overrides(model_cfg(model="001"))
    cfg = load_config(None, overrides)
    assert cfg.get_path("semantic.model") == "001"


# --------------------------------------------------------------------------- #
# 密钥：只在内存
# --------------------------------------------------------------------------- #
def test_key_goes_to_env_and_is_cleared(monkeypatch):
    monkeypatch.delenv(UI_KEY_ENV, raising=False)
    env_name = stage_ui_key(FAKE_KEY)
    assert env_name == UI_KEY_ENV
    assert os.environ[UI_KEY_ENV] == FAKE_KEY
    clear_ui_key()
    assert UI_KEY_ENV not in os.environ


def test_blank_key_does_not_touch_env(monkeypatch):
    monkeypatch.delenv(UI_KEY_ENV, raising=False)
    assert stage_ui_key("   ") is None
    assert UI_KEY_ENV not in os.environ


def test_config_status_masks_key(monkeypatch):
    monkeypatch.delenv(UI_KEY_ENV, raising=False)
    text = describe_model_config(model_cfg())
    assert FAKE_KEY not in text
    assert "已填写" in text
    assert "deepseek-chat" in text


def test_missing_key_fails_fast(monkeypatch):
    monkeypatch.delenv("CSR_TEST_MISSING_KEY", raising=False)
    cfg = load_config(None, [
        "semantic.enabled=true",
        "semantic.provider=openai_compatible",
        "semantic.api_key_env=CSR_TEST_MISSING_KEY",
    ])
    with pytest.raises(ValueError, match="CSR_TEST_MISSING_KEY"):
        _fail_fast_on_missing_key(cfg)


def test_mock_provider_needs_no_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    cfg = load_config(None, ["semantic.enabled=true", "semantic.provider=mock"])
    _fail_fast_on_missing_key(cfg)  # 不应抛错


def test_missing_key_is_reported_by_provider(monkeypatch):
    monkeypatch.delenv("CSR_TEST_MISSING_KEY", raising=False)
    provider = OpenAICompatProvider(model="x", api_key_env="CSR_TEST_MISSING_KEY")
    with pytest.raises(ProviderError, match="CSR_TEST_MISSING_KEY"):
        provider.complete_json(system="s", user="u", schema={}, payload={})


# --------------------------------------------------------------------------- #
# 思考强度 → 请求体
# --------------------------------------------------------------------------- #
def test_reasoning_off_sends_nothing():
    p = OpenAICompatProvider(model="gpt-4o-mini", base_url="https://api.openai.com/v1",
                             reasoning_effort="off")
    body = p.build_body("s", "u")
    assert "reasoning_effort" not in body
    assert body["temperature"] == 0.0
    assert body["response_format"] == {"type": "json_object"}


def test_openai_style_drops_temperature():
    """o 系 / gpt-5 只接受默认 temperature，传 0 会 400。"""
    p = OpenAICompatProvider(model="gpt-5-mini", base_url="https://api.openai.com/v1",
                             reasoning_effort="high")
    body = p.build_body("s", "u")
    assert body["reasoning_effort"] == "high"
    assert "temperature" not in body
    assert p.describe()["temperature"] is None


@pytest.mark.parametrize("effort,field", [
    ("low", {"thinking": {"type": "enabled"}}),
    ("high", {"thinking": {"type": "enabled"}}),
])
def test_deepseek_style_is_binary(effort, field):
    p = OpenAICompatProvider(model="deepseek-chat", base_url="https://api.deepseek.com/v1",
                             reasoning_effort=effort)
    body = p.build_body("s", "u")
    for k, v in field.items():
        assert body[k] == v


def test_qwen_style_maps_effort_to_budget():
    p = OpenAICompatProvider(model="qwen-plus",
                             base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                             reasoning_effort="low")
    body = p.build_body("s", "u")
    assert body["enable_thinking"] is True
    assert body["thinking_budget"] == 1024
    # 显式预算优先于档位预设
    p2 = OpenAICompatProvider(model="qwen-plus", reasoning_style="qwen",
                              reasoning_effort="low", reasoning_budget_tokens=2000)
    assert p2.build_body("s", "u")["thinking_budget"] == 2000


def test_vllm_style_uses_chat_template_kwargs():
    p = OpenAICompatProvider(model="qwen3-8b", base_url="http://127.0.0.1:8000/v1",
                             reasoning_effort="medium", reasoning_style="vllm")
    assert p.build_body("s", "u")["chat_template_kwargs"] == {"enable_thinking": True}


def test_json_mode_can_be_disabled():
    p = OpenAICompatProvider(model="deepseek-reasoner", reasoning_effort="high",
                             json_mode=False)
    assert "response_format" not in p.build_body("s", "u")


def test_auto_style_detection():
    assert resolve_reasoning_style("auto", "https://api.deepseek.com/v1", "x") == "deepseek"
    assert resolve_reasoning_style("auto", "https://dashscope.aliyuncs.com/x", "qwen-plus") == "qwen"
    assert resolve_reasoning_style("auto", "http://localhost:8000/v1", "foo") == "openai"
    assert resolve_reasoning_style("qwen", "https://api.openai.com/v1", "x") == "qwen"


def test_provider_describe_has_no_secret(monkeypatch):
    monkeypatch.setenv("CSR_TEST_DESC_KEY", FAKE_KEY)
    p = OpenAICompatProvider(model="m", api_key_env="CSR_TEST_DESC_KEY",
                             reasoning_effort="medium")
    described = json.dumps(p.describe(), ensure_ascii=False)
    assert FAKE_KEY not in described
    assert p.describe()["key_present"] is True


# --------------------------------------------------------------------------- #
# 启动：端口被占用时自动顺延
# --------------------------------------------------------------------------- #
def test_find_free_port_skips_busy_port():
    import socket

    from src.app.webapp import find_free_port

    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        probe.bind(("127.0.0.1", 0))
        probe.listen(1)
        busy = probe.getsockname()[1]
        picked = find_free_port("127.0.0.1", busy, span=5)
        assert picked != busy
        assert busy < picked < busy + 5
    finally:
        probe.close()


def test_find_free_port_keeps_preferred_when_free():
    import socket

    from src.app.webapp import find_free_port

    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.bind(("127.0.0.1", 0))
    free = probe.getsockname()[1]
    probe.close()   # 立刻释放，理论上仍是空闲的
    assert find_free_port("127.0.0.1", free, span=3) == free


# --------------------------------------------------------------------------- #
# 端到端：密钥不落盘
# --------------------------------------------------------------------------- #
BASE_OVERRIDES = ["punctuation.name=rule", "asr.backend=mock", "asr.allow_mock=true", "vad.backend=energy",
                  "speaker.backend=mfcc", "enhance.mode=none", "alignment.enabled=false",
                  "speaker.recluster.enabled=false", "speaker.resegment.enabled=false"]


@pytest.fixture(scope="module")
def short_audio(tmp_path_factory):
    import make_synthetic_classroom as gen

    out = tmp_path_factory.mktemp("ui_audio")
    meta = gen.build(out, duration=20.0, n_speakers=2, snr_db=18.0, seed=7, name="ui")
    return Path(meta["wav"]), meta


def test_key_never_written_to_outputs(short_audio, tmp_path, monkeypatch):
    """用 mock provider 跑完整流水线（不联网），再逐字节搜产物目录。"""
    from src.pipeline import load_script, run_pipeline

    monkeypatch.setenv("CSR_TEST_UI_KEY", FAKE_KEY)
    wav, meta = short_audio
    cfg = load_config(None, BASE_OVERRIDES + [
        "semantic.enabled=true",
        "semantic.provider=mock",
        "semantic.api_key_env=CSR_TEST_UI_KEY",
    ])
    run_pipeline(wav, cfg, out_dir=tmp_path, script=load_script(meta["script"]),
                 save_intermediate=False)

    hits = []
    for path in tmp_path.rglob("*"):
        if path.is_file() and FAKE_KEY.encode() in path.read_bytes():
            hits.append(str(path))
    assert hits == [], f"密钥泄漏到产物文件: {hits}"


def test_reasoning_setting_recorded_without_key(short_audio, tmp_path, monkeypatch):
    from src.pipeline import load_script, run_pipeline

    monkeypatch.setenv("CSR_TEST_UI_KEY", FAKE_KEY)
    wav, meta = short_audio
    cfg = load_config(None, BASE_OVERRIDES + [
        "semantic.enabled=true",
        "semantic.provider=mock",
        "semantic.api_key_env=CSR_TEST_UI_KEY",
        "semantic.reasoning_effort=high",
        "semantic.reasoning_style=qwen",
    ])
    result = run_pipeline(wav, cfg, out_dir=tmp_path, script=load_script(meta["script"]),
                          save_intermediate=False)
    sem = result.metrics["semantic"]
    assert sem["reasoning_effort"] == "high"
    assert sem["reasoning_style"] == "qwen"
    assert FAKE_KEY not in json.dumps(result.metrics, ensure_ascii=False)
