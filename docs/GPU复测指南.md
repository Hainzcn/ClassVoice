# 独立显卡电脑迁移与复测

本机已完成无模型回归、浏览器联调和冻结转写的统一重新评分。下列步骤在有 NVIDIA 显卡的电脑上执行，用于取得该电脑的真实模型结果和完整性能记录。

## 1 复制工程

复制整个项目，包括 `models/`、`data/` 和所需 `outputs/`。盘符和目录名可以改变。不要复制其他电脑的 conda 环境或 `.venv`。原始录音、标注与冻结输出保留，新的运行写到独立目录。

## 2 配置环境

使用 Python 3.10 或以上的独立环境。先按照 [PyTorch 官方安装器](https://pytorch.org/get-started/locally/)安装匹配驱动的 `torch` 和 `torchaudio`，确认下式返回 True，再安装项目依赖。原项目历史实验为 PyTorch 2.6.0+cu124；这不是对任意新显卡驱动的兼容承诺。

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
python -m pip install -r requirements-inference.txt
python scripts/doctor.py --gpu --out reports/gpu_environment.json
```

压缩音频还需要完整 FFmpeg（同时有 `ffmpeg` 和 `ffprobe`）。本项目支持没有 FFmpeg 时读取普通 WAV，但这不替代 MP3、M4A 或 MP4 的解码依赖。

FunASR 的安装流程参见[官方环境说明](https://github.com/modelscope/FunASR/blob/main/docs/installation/installation.md)。增强后端使用 Transformers 原生 `Qwen3ASRForConditionalGeneration`，需要对应版本，参见[官方模型说明](https://huggingface.co/docs/transformers/model_doc/qwen3_asr)。不要把下载的权重目录当成 Python 推理环境。

## 3 先短录音，再整课

先准备 30 至 60 秒真实课堂片段验证模型能正确加载，再运行整节课。不要用 mock 后端作为准确率或性能结果。以下命令默认关闭语义服务和结果缓存，并使用当前音频生成字源。

```powershell
python scripts/gpu_verify.py --audio data/lecture/short_test.wav --mode fast --out outputs/gpu_smoke_fast
python scripts/gpu_verify.py --audio data/lecture/short_test.wav --mode precise --out outputs/gpu_smoke_precise
python scripts/gpu_verify.py --audio data/lecture/short_test.wav --mode enhanced --out outputs/gpu_smoke_enhanced
```

三种模式分别为传统 Paraformer 链路、Paraformer 加 MTD、Qwen3 加 MTD 与边界修正。增强模式另需 Qwen3-ASR、ForcedAligner 和 Nemotron 权重。若显存不足，记录失败和显卡型号，不把失败运行与成功运行的性能混用。

## 4 正式复测

```powershell
python scripts/gpu_verify.py --audio data/lecture/L6_congcong_50pct.mp3 --mode fast --out outputs/gpu_fast
python scripts/gpu_verify.py --audio data/lecture/L6_congcong_50pct.mp3 --mode precise --out outputs/gpu_precise
python scripts/gpu_verify.py --audio data/lecture/L6_congcong_50pct.mp3 --mode enhanced --out outputs/gpu_enhanced
python scripts/benchmark_frozen.py --project . --runs gpu_fast gpu_precise gpu_enhanced --out reports/gpu_benchmark
```

上例只适用于 L6 参考；更换课堂时必须通过 `--ref` 指定该课堂独立建立的参考，并通过 `--cut-end` 指定相同评测窗口。不能拿 L6 的标注评价其他录音。

记录每次的 `environment.json`、`gpu_verification.json`、`config_used.json`、`metrics.json` 和转写。验收脚本自动保存输入 SHA256、包含导出的完整墙钟耗时和 RTF、PyTorch 分配／保留显存峰值及失败状态；显存统计不等于所有进程的显卡占用。输出目录必须为空，失败后换一个目录重试。统一评分会保存标注与输出的 SHA256、配对覆盖率、条件角色正确率及全参考正确覆盖率。模型推理计时和文字重新评分耗时是两种不同数据。

## 5 验收要求

同一输入、同一人工参考、同一评测窗口下比较各模式。完整耗时必须包括本次字源生成、MTD、人边界处理与导出。使用未参与调参的独立课堂验证泛化；人工时间戳尚未补齐前，不声称已经完成独立帧级精度验收。语义服务另做开关对照，记录改对、误改、费用与延迟。

浏览工作台执行 `python scripts/launch_workbench.py` 或双击根目录 `start_workbench.bat`。前端已构建时无需安装 Node。
