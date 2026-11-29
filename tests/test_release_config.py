"""显式加载默认配置必须保持真实后端，不得静默切回离线替身。"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.config import load_config, BASE_CONFIG
from src.backends.registry import resolve_backends


def test_explicit_base_has_same_real_backends_as_default():
    implicit=resolve_backends(load_config())
    explicit=resolve_backends(load_config(BASE_CONFIG))
    for name, expected in [('vad','fsmn'),('speaker','campplus'),('asr','paraformer')]:
        assert getattr(implicit,name).spec.name == expected
        assert getattr(explicit,name).spec.name == expected
