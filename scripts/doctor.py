"""迁移检查：支持仅浏览结果或 GPU 推理，生成真实环境清单。"""
from __future__ import annotations
import argparse
import importlib.util
import importlib.metadata
import json
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def inspect(require_gpu=False):
    packages = {}
    for name in ["numpy", "scipy", "fastapi", "uvicorn", "python-multipart", "funasr", "modelscope", "torch", "torchaudio", "transformers", "jieba"]:
        try: packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: packages[name] = None
    gpu = {"available": False, "devices": []}
    if importlib.util.find_spec("torch"):
        try:
            import torch
            gpu.update(available=torch.cuda.is_available(), torch_cuda=torch.version.cuda)
            if gpu["available"]:
                gpu["devices"] = [{"name": torch.cuda.get_device_name(i), "vram_gb": round(torch.cuda.get_device_properties(i).total_memory / 1024**3, 2)} for i in range(torch.cuda.device_count())]
        except Exception as exc: gpu["error"] = str(exc)
    result = {"checked_at": datetime.now(timezone.utc).isoformat(), "project_root": str(ROOT),
              "python": sys.version, "executable": sys.executable, "platform": platform.platform(),
              "packages": packages, "gpu": gpu, "ffmpeg": shutil.which("ffmpeg"), "ffprobe": shutil.which("ffprobe"),
              "frontend_built": (ROOT / "frontend/dist/index.html").is_file(), "model_cache": str(ROOT / "models/modelscope")}
    problems = []
    if sys.version_info < (3, 10): problems.append("需要 Python 3.10 或更高版本")
    if require_gpu:
        if not gpu["available"]: problems.append("CUDA 不可用，请检查显卡驱动与 GPU 版 PyTorch")
        for name in ("funasr", "modelscope", "torchaudio"):
            if not packages[name]: problems.append(f"缺少 {name}")
        for name in ("ffmpeg", "ffprobe"):
            if not result[name]: problems.append(f"缺少 {name}，请安装完整 FFmpeg 并加入 PATH")
    result["problems"] = problems
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    result = inspect(args.gpu)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return 1 if result["problems"] else 0


if __name__ == "__main__": raise SystemExit(main())
