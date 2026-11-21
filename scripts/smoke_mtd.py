"""MOSS-Transcribe-Diarize 五分钟冒烟：只看"它给这对师生打的标签对不对"。

不做评测、不进流水线。用法：

    conda activate torch
    python scripts/smoke_mtd.py --audio data/lecture/L6_congcong.mp3 \
        --start 1015 --dur 300 --out reports/mtd_smoke_L6_1015.md

权重放 models/modelscope/models/OpenMOSS--MOSS-Transcribe-Diarize，
从 ModelScope 镜像拉（无需代理）：

    MODELSCOPE_CACHE=models/modelscope python -m modelscope.cli.cli download \
        --model OpenMOSS/MOSS-Transcribe-Diarize \
        --local_dir models/modelscope/models/OpenMOSS--MOSS-Transcribe-Diarize
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

DEFAULT_MODEL = "models/modelscope/models/OpenMOSS--MOSS-Transcribe-Diarize"
PROMPT = (
    "请将音频转写为文本，每一段需以起始时间戳和说话人编号（[S01]、[S02]、[S03]…）开头，"
    "正文为对应的语音内容，并在段末标注结束时间戳，以清晰标明该段语音范围。"
)

# 输出形如：[12.26][S02]文本[13.81]；兼容 [00:01] 与说话人无方括号的写法
_SEG = re.compile(
    r"\[(?P<start>\d+(?:\.\d+)?|[\d:]+)\]\s*"
    r"\[?(?P<spk>S\d+)\]?\s*"
    r"(?P<text>.*?)"
    r"(?=\[\d+(?:\.\d+)?\]\s*\[?S\d+\]?|\Z)",
    re.S,
)
_END = re.compile(r"\[(?P<end>\d+(?:\.\d+)?|[\d:]+)\]\s*$")


def _to_sec(tok: str) -> float:
    if ":" in tok:
        parts = [float(p) for p in tok.split(":")]
        acc = 0.0
        for p in parts:
            acc = acc * 60 + p
        return acc
    return float(tok)


def extract(audio: Path, start: float, dur: float, dst: Path) -> None:
    """用 ffmpeg 截一段，转 16 kHz 单声道（模型只吃 16 k）。"""
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(audio),
        "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(dst),
    ]
    subprocess.run(cmd, check=True)


def load_wav(path: Path) -> np.ndarray:
    import soundfile as sf

    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if sr != 16000:
        raise ValueError(f"期望 16 kHz，实际 {sr}")
    return np.asarray(audio, dtype=np.float32)


def parse(text: str) -> list[dict]:
    out = []
    for m in _SEG.finditer(text):
        body = m.group("text").strip()
        end = None
        tail = _END.search(body)
        if tail:
            end = _to_sec(tail.group("end"))
            body = body[: tail.start()].strip()
        out.append(
            {
                "start": _to_sec(m.group("start")),
                "end": end,
                "speaker": m.group("spk"),
                "text": re.sub(r"\s+", " ", body),
            }
        )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--dur", type=float, default=300.0)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default="reports/mtd_smoke.md")
    ap.add_argument("--max-new-tokens", type=int, default=6144)
    ap.add_argument("--hotwords", default="朱自清, 匆匆, 一去不复返, 杨柳枯了")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor

    tmp = Path(tempfile.mkdtemp(prefix="mtd_smoke_")) / "clip.wav"
    t0 = time.time()
    extract(Path(args.audio), args.start, args.dur, tmp)
    audio = load_wav(tmp)
    print(f"[data] {len(audio) / 16000:.1f} s 音频就绪（{time.time() - t0:.1f} s）")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"[load] {args.model} -> {device}/{dtype}")
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model, trust_remote_code=True, dtype="auto", attn_implementation="sdpa"
        )
        .to(dtype=dtype)
        .to(device)
        .eval()
    )
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)

    prompt = PROMPT + (f"热词提示：{args.hotwords}" if args.hotwords else "")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "audio", "audio": str(tmp)},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=text, audio=[audio])

    t1 = time.time()
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            use_cache=True,
        )
    gen = out[:, inputs["input_ids"].shape[1]:]
    raw = processor.tokenizer.batch_decode(gen, skip_special_tokens=True)[0]
    elapsed = time.time() - t1
    segs = parse(raw)

    peak = torch.cuda.max_memory_allocated() / 1024**2 if device == "cuda" else 0.0
    print(f"[gen] {elapsed:.1f} s，RTF {elapsed / (len(audio) / 16000):.3f}，峰值显存 {peak:.0f} MB，{len(segs)} 段")

    lines = [
        f"# MTD 冒烟 · {Path(args.audio).name} {args.start:.0f}–{args.start + args.dur:.0f} s",
        "",
        f"- 模型：`{args.model}`（0.9B，Apache-2.0）",
        f"- 硬件：{device}，峰值显存 {peak:.0f} MB，耗时 {elapsed:.1f} s"
        f"（RTF {elapsed / (len(audio) / 16000):.3f}）",
        f"- 热词：{args.hotwords or '无'}",
        f"- 段落数：{len(segs)}",
        "",
        "| # | 起 | 止 | 标签 | 文本 |",
        "|---|---|---|---|---|",
    ]
    for i, s in enumerate(segs, 1):
        end = f"{s['end']:.2f}" if s["end"] is not None else ""
        lines.append(f"| {i} | {s['start']:.2f} | {end} | {s['speaker']} | {s['text']} |")
    lines += ["", "## 原始输出", "", "```", raw.strip(), "```", ""]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(lines), encoding="utf-8")
    print(f"[out] {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
