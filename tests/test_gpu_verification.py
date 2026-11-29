"""迁移验收必须保留失败证据，并避免覆盖旧实验。"""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


def load_script():
    source = Path(__file__).resolve().parents[1] / "scripts/gpu_verify.py"
    spec = importlib.util.spec_from_file_location("gpu_verify_test", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_gpu_environment_failure_is_recorded(tmp_path, monkeypatch):
    module = load_script()
    audio = tmp_path / "sample.wav"
    audio.write_bytes(b"classroom-test-input")
    out = tmp_path / "new-run"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MODELSCOPE_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "inspect", lambda **kw: {"problems": ["CUDA unavailable"]})
    monkeypatch.setattr(module.sys, "argv", ["gpu_verify.py", "--audio", str(audio), "--out", str(out)])
    with pytest.raises(SystemExit, match="CUDA unavailable"):
        module.main()
    record = json.loads((out / "gpu_verification.json").read_text(encoding="utf-8"))
    assert record["status"] == "environment_failed"
    assert record["audio_sha256"] == hashlib.sha256(audio.read_bytes()).hexdigest()
    assert (out / "environment.json").exists()


def test_gpu_verification_preserves_existing_run(tmp_path, monkeypatch):
    module = load_script()
    audio = tmp_path / "sample.wav"
    audio.write_bytes(b"audio")
    out = tmp_path / "existing"
    out.mkdir()
    original = out / "transcript.json"
    original.write_text("original result", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MODELSCOPE_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module.sys, "argv", ["gpu_verify.py", "--audio", str(audio), "--out", str(out)])
    with pytest.raises(SystemExit, match="非空"):
        module.main()
    assert original.read_text(encoding="utf-8") == "original result"
