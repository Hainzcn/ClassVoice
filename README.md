# 课声课堂语音分析工作台

**数字语音处理课程期末作业**。输入课堂录音，输出带师生角色和时间戳的转写、教学指标，并支持回听、人工复核与多格式导出。项目的声学与识别模型来自开源，本组实现课堂适配、边界处理、指标、复核工作台和评价工具。

## 快速开始

按你手上的东西选一条路，三条互斥，不用都做。

| 你手上的东西 | 走哪条 | 首次耗时 |
|---|---|---|
| 一个压缩包（解压即用） | [A 压缩包](#a-压缩包解压即用) | 约 5 分钟，需联网一次 |
| 能 `git clone`（读代码、复现） | [B 仓库克隆](#b-仓库克隆开发与复现) | 约 3 分钟，需联网 |
| 有 Docker（不想装 Python） | [C 容器](#c-容器不装-python) | 2 分钟起，需联网 |

三条路的共同点：**只浏览已保存的结果，都不需要 GPU、模型权重或任何外部接口**。只有要新建分析时才需要真实模型依赖、约 8.1 GiB 权重和 NVIDIA 显卡。

### A 压缩包：解压即用

前置：Windows 10/11 x64、**已安装 64 位 Python 3.12**、首次运行时能联网。

1. 把 zip 解压到路径较短的本地目录，例如 `D:\课声`。解压后是一个 `ClassVoice` 文件夹，**所有操作都在这个文件夹里进行**；不要放在 OneDrive、坚果云等同步盘，同步盘会锁住 `.venv` 里的文件导致安装中断。
2. 双击 `ClassVoice\setup_workbench.bat`。首次运行会创建 `.venv` 并安装网页依赖（`requirements-web.txt`），约 2–5 分钟，**这一步必须联网**。
3. 结束后浏览器自动打开 `http://127.0.0.1:8000`。关闭命令行窗口即停止服务。
4. 以后每次使用只需双击 `start_workbench.bat`，离线可用，不再装依赖。

包内已带：预构建网页、历史运行结果、原课堂录音、评分与验证记录。
不需要：Node、GPU、FFmpeg、模型权重（约 8.1 GiB）、大模型密钥。

双击后窗口一闪而过、或提示找不到 Python：先看 [环境与启动说明](docs/环境与启动说明.pdf)，再在文件夹里执行 `python scripts/doctor.py` 自检，它会逐项报告 Python 版本、依赖和目录状态。

### B 仓库克隆：开发与复现

前置：Python 3.10 以上、Node 20.19+/22、能联网。

```powershell
git clone https://github.com/Hainzcn/ClassVoice.git
cd ClassVoice

# 1. 前端：仓库不含 dist，需自己构建
cd frontend
npm ci
npm run build
cd ..

# 2. 后端：建独立环境，依赖不要装进全局 Python
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-web.txt

# 3. 自检后启动
.venv\Scripts\python.exe scripts/doctor.py
.venv\Scripts\python.exe scripts/launch_workbench.py
```

（用 Git Bash 时把 `.venv\Scripts\python.exe` 换成 `.venv/Scripts/python.exe`。）

仓库不含录音、模型权重和历史运行结果，所以首次打开时**历史列表是空的**——这是正常的，不是配置失败。要查看已保存结果，需要另外取得 `outputs/` 与 `data/` 目录，说明见 [交付与打包说明](docs/交付打包说明.md)。

### C 容器：不装 Python

前置：Docker 24+ 与 Compose v2；真实推理另需 NVIDIA 驱动 ≥ 550 和 `nvidia-container-toolkit`。

```bash
docker compose up -d web                   # 浏览、复核、导出；约 1.3 GB，首次构建约 2 分钟
docker compose --profile gpu up -d gpu     # 真实推理；约 6 GB，首次 10 分钟以上
bash scripts/build_images.sh               # 可选：一次构建并在容器内自检（pytest + health）
```

镜像**不在任何镜像仓库发布**：web 1.3 GB、GPU 约 6 GB 的分发成本高于它带来的便利，仓库只保留 `Dockerfile`，需要的人本地构建。模型权重不进镜像，由 `./models` 外挂；首次跑推理前执行 `python scripts/fetch_models.py --group fast`。构建要求与境内网络注意事项见 [交付与打包说明](docs/交付打包说明.md) 第 5.2 节。

## 功能演示

[![课声工作台功能演示](docs/demo_cover.png)](demo/课声功能演示_最终版.mp4)

4 分 08 秒，中文字幕，使用已保存结果进行页面实录。点击封面或[直接打开视频](demo/课声功能演示_最终版.mp4)。

## 三种分析模式

| 模式 | 流程 | 使用条件 |
|---|---|---|
| 快速 | FSMN、CAM++、自适应分块、Paraformer、重聚与拆分 | 安装真实模型依赖 |
| 精细 | 为本次音频生成 Paraformer 字源，再结合 MTD 原子人边界 | 额外 MTD 权重，推荐 NVIDIA GPU |
| 增强 | 为本次音频生成 Qwen3 字源，结合 MTD、边界复核和跨原子回退 | 额外 Qwen3、ForcedAligner、Nemotron 权重与兼容 GPU 环境 |

新建分析保留原录音时间轴，避免裁去片头后回听位置偏移。精细与增强模式不会默认借用另一节课的转写。其完整计时包括当前字源生成。语义复核默认关闭，先完成声学分析后可单独运行；语义版另存，不覆盖原始版。没有经过验证的模式优势不外推到所有课堂。

真实推理：先安装与驱动匹配的 `torch` 和 `torchaudio`，再安装 `requirements-inference.txt`。压缩音频需要完整 FFmpeg（`ffmpeg`、`ffprobe`）；普通 WAV 在无 FFmpeg 时可由本地回退读取。具体步骤见 [GPU 复测指南](docs/GPU复测指南.md)。

## 工作台功能

- 录音上传、真实服务状态、处理进度、失败信息与合作式取消；本机模型任务串行执行。
- 历史结果搜索，原始版、语义版与人工版切换。
- 原始录音回听、句子定位、角色时间轴与关键词／角色／待复核筛选。
- 人工修改文字、已有说话人标签和起止时间；校验后重新计算指标并保留修改日志。
- 教师提问与学生应答候选及等待时间。候选采用显式规则，不能直接视为人工认可的互动事件。
- 下载字幕 SRT、转写 TXT／JSON、逐句 CSV、指标和 RTTM。

自动提问与角色标签均可能出错。教师占比按有效发声时长计算，语速按教师发声时长计算；发声标签数量不等于实际学生人数。结果用于课堂复盘，不直接作为教学质量评分。

## 测试与评分

```powershell
python -m pytest tests -q
python scripts/benchmark_frozen.py --project . --out reports/release_benchmark
```

无模型测试显式使用模拟识别、能量 VAD、MFCC 和规则标点，不下载模型，也不能作为真实性能结果。测试支持普通 WAV，无需 FFmpeg。

`benchmark_frozen.py` 只重新评分已有转写，不重新运行模型。默认参考为 L6 320 行／4235 字、起点小于 2333 秒的统一窗口。输出包含参考和转写 SHA256、配置哈希、配对覆盖、已配对行角色正确率、全参考正确覆盖率和文字指标。更换课堂须同时指定对应 `--ref` 和 `--cut-end`。

本轮已保存结果的统一复评：

| 方案 | 已配对行角色正确率 | 配对覆盖率 | 全参考正确覆盖率 | CER | 分角色拼接字面准确率 |
|---|---:|---:|---:|---:|---:|
| 传统优化 V2 | 84.95% | 87.19% | 74.06% | 7.11% | 80.35% |
| MTD 精细 P1c | 96.69% | 85.00% | 82.19% | 7.60% | 88.64% |
| Qwen3 增强 P2 | 97.93% | 90.62% | 88.75% | 6.73% | 90.41% |

以上只适用于本课与已冻结输出，详情在 `reports/release_benchmark/`。它不是当前电脑重新推理的成绩，历史 190 秒等 GPU 数字也不代表新增组合模式的完整耗时。

## 在显卡电脑复测

```powershell
python scripts/doctor.py --gpu --out reports/gpu_environment.json
python scripts/gpu_verify.py --audio data/lecture/L6_congcong_50pct.mp3 --mode enhanced --out outputs/gpu_enhanced
```

先用短片段确认环境，再测整课。保留实际显卡、驱动对应的 CUDA／PyTorch、模型版本、完整耗时与失败记录；独立测试课不应参与阈值调整。已有30行局部确认记录，整课时间戳和真实用户试用仍属于后续研究，本次不追加为提交前必做。

本机已在 RTX 4060 Laptop 8 GB 上完成快速、精细、增强三种模式的整课推理，产物在 `outputs/gpu_l6_*`，环境与汇总在 `reports/gpu_retest/summary.json`，同参考重新评分在 `reports/gpu_retest/manifest.json`。输入先由 MP3 解码为 16 kHz 单声道 WAV，因此耗时不含容器解码；本机没有可用的 FFmpeg，`gpu_verify.py` 需加 `--allow-wav-without-ffmpeg` 才能跳过该检查（压缩音频仍必须安装 FFmpeg）。

## 新增的验证脚本

```powershell
python scripts/make_time_candidates.py --run outputs/l6_mtd_p2_snap
python scripts/eval_region_ref.py --run outputs/gpu_l6_enhanced --window 440:468 --out reports/recheck_region.json
python scripts/semantic_ab.py --run outputs/l6_mtd_p2_snap --provider openai_compatible --model <模型名>
python scripts/compare_modes_agreement.py --a outputs/gpu_holdout_fast --b outputs/gpu_holdout_enhanced
```

`make_time_candidates.py` 只生成机器候选并写进 `annot/L6_congcong/时间标注候选_自动对齐.xlsx`，人工填「人工确认起/止」后才算真值；`eval_region_ref.py` 的分母只含已确认行，`--use-candidate` 仅用于跑通流程，输出会标记为 `machine_candidate`。`semantic_ab.py` 复用同一份冻结转写做开关对照，mock 只能验证脚本、不能作为结论。`compare_modes_agreement.py` 报告两模式一致性，不是准确率。真实用户试用表在 `reports/user_trial/试用记录表.xlsx`，需由试用者本人填写。

## 开发与产物

前端开发：在 `frontend` 执行 `npm ci`、`npm run dev`；生产构建为 `npm run build`。后端开发入口为 `uvicorn src.app.api:app --host 127.0.0.1 --port 8000`。

主要目录：`src/` 为流水线及服务，`frontend/` 为工作台，`configs/` 为实验与默认配置，`annot/` 为参考标注，`outputs/` 为运行结果，`reports/` 为可追溯评分与验证记录，`docs/` 为报告和交付说明。逐个目录的用途见 [项目文件导航](项目文件导航.md)。

人工结果命名为 `transcript_manual.*`、`metrics_manual.json`、`diarization_manual.rttm`，修改日志为 `manual_review_log.json`。改字或改时间后不保留失效的字级时间戳。原始和语义产物保留。

参考：[FunASR 安装说明](https://github.com/modelscope/FunASR/blob/main/docs/installation/installation.md)、[Qwen3 ASR Transformers 文档](https://huggingface.co/docs/transformers/model_doc/qwen3_asr)、[MOSS 模型卡](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize)。旧开发说明保存在 `docs/README_legacy.md`，不作为当前启动指引。

## 当前交付版本

- [报告 PDF](docs/课程报告_最终版.pdf) · [可编辑 Word](docs/课程报告_最终版.docx)：44 页，成员信息、分工、个人体会和 AI 声明待小组填写。
- [功能演示视频](demo/课声功能演示_最终版.mp4)：4 分 08 秒，中文字幕，使用保存结果进行页面实录。
- [环境与启动说明](docs/环境与启动说明.pdf) · [模型权重说明](docs/模型权重说明.txt)。
- [交付与打包说明](docs/交付打包说明.md)：模型与环境清单、两档交付包与压缩格式选择、容器本地构建清单。
- [工程与迁移验证摘要](reports/final_delivery_summary.json) · [三模式 GPU 实测](reports/gpu_retest/summary.json) · [真实语义开关对照](reports/semantic_ab/semantic_ab_real.json)。
- [本次交付整理记录](docs/本次交付整理记录.md)。旧报告保留作历史记录。

GitHub 仓库同步源码、报告、视频与轻量验证记录，不含模型、录音和历史输出。需要离线包时执行 `python scripts/package_submission.py --profile code`（约 36 MiB，可公开）或 `--profile full`（约 482 MiB，含原录音与运行结果，仅私下交付），细节见 [交付与打包说明](docs/交付打包说明.md)。克隆后先在 `frontend` 执行 `npm ci` 和 `npm run build`。仅安装网页依赖不会生成历史录音与结果。

本地完整代码提交包已含生产前端、原录音、GPU固定WAV输入、保存结果和评价依据；不含原机环境、node_modules和约8.1GiB模型权重。普通网页验收无需权重，新录音推理按模型说明复制或下载。首次安装依赖需要联网，配置完成后查看保存结果无需外部模型接口。

本次三模式新推理：快速226.29s/RTF0.090、精细1054.54s/0.418、增强1502.13s/0.596；同参考CER依次7.46%、7.98%、7.96%。计时分母2521.04秒，评分按句起点<2333秒，输入预解码不计时；勿与历史最佳冻结输出混用。
