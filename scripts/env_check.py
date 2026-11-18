"""环境自检：在跑长任务之前确认依赖、GPU、磁盘与后端可用性。

用法：
    python scripts/env_check.py            # 人类可读
    python scripts/env_check.py --json     # 机器可读（写入报告的环境说明）
"""

from __future__ import annotations

import argparse
import importlib
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

CORE = [
    ("numpy", "数值计算"),
    ("scipy", "信号处理/聚类/匈牙利算法"),
    ("yaml", "配置"),
    ("matplotlib", "图表"),
    ("pandas", "表格"),
]
OPTIONAL = [
    ("torch", "Paraformer / CAM++ / FSMN 后端"),
    ("funasr", "Paraformer 识别"),
    ("modelscope", "模型与权重下载"),
    ("faster_whisper", "Whisper 后端（E5 对照）"),
    ("gradio", "网页端 M6"),
    ("soundfile", "非 wav 读取（可选）"),
]


def pkg_version(name: str) -> str | None:
    try:
        module = importlib.import_module(name)
        return str(getattr(module, "__version__", "unknown"))
    except Exception:
        return None


def run(cmd: list[str]) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        if out.returncode != 0:
            return None
        return (out.stdout or out.stderr).strip().splitlines()[0]
    except Exception:
        return None


def gpu_info() -> dict:
    info: dict = {"available": False, "torch_installed": False}
    try:
        import torch

        info["torch_installed"] = True
        info["torch_version"] = torch.__version__
        info["available"] = bool(torch.cuda.is_available())
        if info["available"]:
            info["name"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            info["total_memory_gb"] = round(props.total_memory / 1024 ** 3, 2)
            info["cuda"] = torch.version.cuda
    except Exception:
        pass
    if not info["available"]:
        out = run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"])
        if out:
            info["nvidia_smi"] = out
    return info


def disk_info(paths: list[str]) -> dict:
    out = {}
    for path in paths:
        p = Path(path)
        anchor = p if p.exists() else Path(path).anchor
        try:
            usage = shutil.disk_usage(str(anchor))
            out[str(anchor)] = {
                "total_gb": round(usage.total / 1024 ** 3, 1),
                "free_gb": round(usage.free / 1024 ** 3, 1),
            }
        except Exception:
            continue
    return out


def collect() -> dict:
    report: dict = {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "core": {},
        "optional": {},
        "tools": {
            "ffmpeg": run(["ffmpeg", "-version"]),
            "ffprobe": run(["ffprobe", "-version"]),
            "pandoc": run(["pandoc", "--version"]),
        },
        "gpu": gpu_info(),
        "disk": disk_info([".", "A:/", "F:/"]),
    }
    for name, _purpose in CORE:
        report["core"][name] = pkg_version(name)
    for name, _purpose in OPTIONAL:
        report["optional"][name] = pkg_version(name)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="环境自检")
    parser.add_argument("--json", action="store_true", help="输出 JSON")
    args = parser.parse_args()

    report = collect()
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    print("=" * 64)
    print(f"Python      : {report['python']} ({report['executable']})")
    print(f"平台        : {report['platform']}")
    print("-" * 64)
    for label, items in (("核心依赖", CORE), ("可选依赖", OPTIONAL)):
        print(f"{label}:")
        for name, purpose in items:
            version = report["core"].get(name) if label == "核心依赖" else report["optional"].get(name)
            mark = "✓" if version else "✗"
            print(f"  {mark} {name:<18} {version or '未安装':<12} {purpose}")
    print("-" * 64)
    for tool, line in report["tools"].items():
        print(f"  {'✓' if line else '✗'} {tool:<10} {line or '未找到'}")
    print("-" * 64)
    gpu = report["gpu"]
    if gpu.get("available"):
        print(f"  GPU        : {gpu.get('name')} ({gpu.get('total_memory_gb')} GB, CUDA {gpu.get('cuda')})")
    elif gpu.get("nvidia_smi"):
        reason = "torch 为 CPU 版，CUDA 不可用" if gpu.get("torch_installed") else "未安装 torch"
        print(f"  GPU        : {gpu['nvidia_smi']}（{reason}）")
    else:
        print("  GPU        : 未检测到")
    for path, usage in report["disk"].items():
        print(f"  磁盘 {path:<6}: 可用 {usage['free_gb']} GB / {usage['total_gb']} GB")
    print("=" * 64)

    missing_core = [n for n, _ in CORE if not report["core"].get(n)]
    if missing_core:
        print(f"缺少核心依赖 {missing_core}：pip install -r requirements.txt")
        return 1
    if not report["tools"]["ffmpeg"]:
        print("缺少 ffmpeg：无法解码音频（硬依赖）")
        return 1
    if not report["optional"].get("torch"):
        print("提示：未安装 torch，当前只能用能量 VAD + MFCC 声纹 + mock 识别。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
