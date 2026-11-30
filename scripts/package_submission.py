"""生成可交付的压缩包，并输出 SHA256 清单。

两档用途不同，别混发：

  python scripts/package_submission.py --profile code    # 可公开：源码+报告+前端，无录音无权重
  python scripts/package_submission.py --profile full    # 给老师：再加原录音与历史运行结果

格式三选一：

  --format zip     给 Windows 用户的默认选择，资源管理器双击即可解压
  --format targz   给 Linux/macOS，保留 .sh 的可执行位，体积略小
  --format both    两种都出，各带一份 SHA256 清单

模型权重（约 8.1 GiB）始终排除，按 docs/模型权重说明.txt 单独复制或用
scripts/fetch_models.py 下载。生成的压缩包落在 dist_packages/。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tarfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "dist_packages"
TOP = "ClassVoice"

# 任何一档都不进包
ALWAYS_SKIP_DIRS = {
    ".git", ".venv", "venv", "models", "node_modules", "__pycache__", ".pytest_cache",
    ".workbuddy", ".VSCodeCounter", ".screenshots", "exp_ext", "dist_packages", ".idea",
}
ALWAYS_SKIP_SUFFIX = {".pyc", ".pyo", ".zip", ".7z", ".log", ".tmp", ".tsbuildinfo"}
ALWAYS_SKIP_NAMES = {"Thumbs.db", ".DS_Store", "desktop.ini", "tmp_atoms.py"}

AUDIO_SUFFIX = {".mp3", ".wav", ".flac", ".m4a", ".opus", ".aac"}

# 已压缩的媒体不再二次压缩，省时间
STORE_SUFFIX = AUDIO_SUFFIX | {".mp4", ".png", ".jpg", ".jpeg", ".docx", ".xlsx", ".pdf"}

# code 档排除：历史运行结果与原录音（含他人课堂录音，不宜公开托管）
CODE_SKIP_DIRS = {"outputs", "work", "data"}
# full 档保留 data 全量、outputs 全量，work 只带 GPU 固定输入
FULL_WORK_KEEP = ("lecture/L6", "lecture/_匆匆", "audio")


def should_skip(rel: Path, profile: str) -> bool:
    parts = rel.parts
    if any(p in ALWAYS_SKIP_DIRS for p in parts):
        return True
    if rel.name in ALWAYS_SKIP_NAMES or rel.suffix.lower() in ALWAYS_SKIP_SUFFIX:
        return True
    if profile == "code":
        if parts and parts[0] in CODE_SKIP_DIRS:
            return True
        if rel.suffix.lower() in AUDIO_SUFFIX:
            return True
    else:
        if parts and parts[0] == "work":
            sub = "/".join(parts[1:])
            return not any(sub.startswith(k) for k in FULL_WORK_KEEP)
    return False


def iter_files(profile: str):
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(ROOT)
        if should_skip(rel, profile):
            continue
        yield path, rel


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tar_mode(info: tarfile.TarInfo) -> tarfile.TarInfo:
    """Windows 上 stat 出来的权限位不可信，脚本统一补可执行位。

    不补的话 tar 记录的是 0644，解压到 Linux 后 `bash scripts/build_images.sh`
    虽然还能跑（用 bash 显式调用），但 `./scripts/build_images.sh` 会 Permission denied。
    """
    name = info.name
    if name.endswith((".sh", ".py")):
        info.mode = 0o755 if name.endswith(".sh") else 0o644
    elif name.endswith((".bat", ".cmd")):
        info.mode = 0o644
    return info


def build_zip(zip_path: Path, files: list[tuple[Path, Path]], verbose: bool) -> int:
    raw = 0
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path, rel in files:
            raw += path.stat().st_size
            method = zipfile.ZIP_STORED if path.suffix.lower() in STORE_SUFFIX else zipfile.ZIP_DEFLATED
            zf.write(path, arcname=str(Path(TOP) / rel), compress_type=method)
            if verbose and len(files) > 800 and len(zf.namelist()) % 200 == 0:
                print(f"  ...{len(zf.namelist())}/{len(files)}", flush=True)
    return raw


def build_targz(tgz_path: Path, files: list[tuple[Path, Path]], verbose: bool) -> int:
    raw = 0
    count = 0
    with tarfile.open(tgz_path, "w:gz", compresslevel=6, format=tarfile.PAX_FORMAT) as tf:
        for path, rel in files:
            raw += path.stat().st_size
            tf.add(path, arcname=f"{TOP}/{rel.as_posix()}", filter=_tar_mode, recursive=False)
            count += 1
            if verbose and len(files) > 800 and count % 200 == 0:
                print(f"  ...{count}/{len(files)}", flush=True)
    return raw


def write_manifest(out_dir: Path, archive: Path, profile: str, files: int, raw: int, fmt: str) -> dict:
    size = archive.stat().st_size
    digest = sha256(archive)
    manifest = {
        "profile": profile,
        "format": fmt,
        "file": archive.name,
        "files": files,
        "raw_bytes": raw,
        "archive_bytes": size,
        "sha256": digest,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    # 清单名带上完整后缀（含 .zip / .tar.gz）；否则同时出两种格式时后者会覆盖前者
    (out_dir / f"{archive.name}.sha256.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"  -> {archive.name}  {size / (1 << 20):.1f} MiB   sha256 {digest[:16]}…")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", choices=["code", "full"], default="code")
    ap.add_argument(
        "--format",
        dest="fmt",
        choices=["zip", "targz", "both"],
        default="zip",
        help="zip 给 Windows 用户（默认）；targz 给 Linux/macOS；both 两种都出",
    )
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d")
    label = "代码与报告" if args.profile == "code" else "完整交付"

    files = list(iter_files(args.profile))
    print(f"打包 profile={args.profile}（{label}），共 {len(files)} 个文件，格式 {args.fmt}")
    if not files:
        print("没有匹配到任何文件，检查 --profile 与工作目录。")
        return 1

    targets = ["zip", "targz"] if args.fmt == "both" else [args.fmt]
    results = []
    for fmt in targets:
        # 文件名只用 ASCII：GitHub Release 会丢弃附件名里的非 ASCII 字符，
        # 中文名上传后会变成 "ClassVoice_20261201_code_.zip"
        stem = f"ClassVoice_{stamp}_{args.profile}"
        if fmt == "zip":
            archive = args.out_dir / f"{stem}.zip"
            raw = build_zip(archive, files, verbose=True)
        else:
            archive = args.out_dir / f"{stem}.tar.gz"
            raw = build_targz(archive, files, verbose=True)
        results.append(write_manifest(args.out_dir, archive, args.profile, len(files), raw, fmt))

    if len(results) > 1:
        base = results[0]["archive_bytes"]
        for m in results[1:]:
            delta = (m["archive_bytes"] - base) / base * 100
            print(f"体积差：{m['format']} 比 {results[0]['format']} {delta:+.1f}%")
    print(f"原始体积 {results[0]['raw_bytes'] / (1 << 20):.1f} MiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
