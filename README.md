# 课声课堂语音分析工作台

数字语音处理课程实践项目。输入课堂录音，输出带师生角色和时间戳的转写、教学指标，并支持回听、人工复核与多格式导出。项目的声学与识别模型来自开源，本组实现课堂适配、边界处理、指标、复核工作台和评价工具。

## 快速启动

教师验收和新电脑首次配置的分步说明见 [环境与启动说明](docs/环境与启动说明.pdf)，另提供同名 Word 与纯文本版。

教师使用提交包时，完整解压后双击 `setup_workbench.bat`；已配置环境则双击 `start_workbench.bat`。推荐网页环境 Python 3.12。命令行步骤见环境说明。

Python 3.10 或以上。在项目根目录执行：

```powershell
python -m pip install -r requirements-web.txt
python scripts/doctor.py
python scripts/launch_workbench.py
```

从 GitHub 克隆后，需要先在 `frontend` 执行 `npm ci` 和 `npm run build` 生成网页。录音、模型权重、历史运行输出和本机 Python 环境保留在完整交付包或本地目录，按本说明准备；它们不随 Git 仓库下载。查看已有结果须同时提供所选 `outputs` 运行目录及对应原录音。

也可在激活正确环境后双击 `start_workbench.bat`。启动器自动定位工程目录、设置项目模型缓存、寻找空闲本地端口并打开网页。已提供 `frontend/dist` 时无需 Node；仅浏览保存结果和人工复核无需 GPU、FunASR 或大模型密钥。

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

主要目录：`src/` 为流水线及服务，`frontend/` 为工作台，`configs/` 为实验与默认配置，`annot/` 为参考标注，`outputs/` 为运行结果，`reports/` 为可追溯评分与验证记录，`docs/` 为报告和交付说明。

人工结果命名为 `transcript_manual.*`、`metrics_manual.json`、`diarization_manual.rttm`，修改日志为 `manual_review_log.json`。改字或改时间后不保留失效的字级时间戳。原始和语义产物保留。

参考：[FunASR 安装说明](https://github.com/modelscope/FunASR/blob/main/docs/installation/installation.md)、[Qwen3 ASR Transformers 文档](https://huggingface.co/docs/transformers/model_doc/qwen3_asr)、[MOSS 模型卡](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize)。旧开发说明保存在 `docs/README_legacy.md`，不作为当前启动指引。

## 当前交付版本

- [报告 PDF](docs/课程报告_最终版.pdf) · [可编辑 Word](docs/课程报告_最终版.docx)：44 页，成员信息、分工、个人体会和 AI 声明待小组填写。
- [功能演示视频](demo/课声功能演示_最终版.mp4)：4 分 08 秒，中文字幕，使用保存结果进行页面实录。
- [环境与启动说明](docs/环境与启动说明.pdf) · [模型权重说明](docs/模型权重说明.txt)。
- [工程与迁移验证摘要](reports/final_delivery_summary.json) · [三模式 GPU 实测](reports/gpu_retest/summary.json) · [真实语义开关对照](reports/semantic_ab/semantic_ab_real.json)。
- [本次交付整理记录](docs/本次交付整理记录.md)。旧报告保留作历史记录。

GitHub 仓库同步源码、报告、视频与轻量验证记录。约 371 MiB 的完整代码与演示数据 ZIP，以及模型、原始录音和保存输出在本地硬盘独立保留；它们不随 Git 克隆下载。克隆后先在 `frontend` 执行 `npm ci` 和 `npm run build`。仅安装网页依赖不会生成历史录音与结果。

本地完整代码提交包已含生产前端、原录音、GPU固定WAV输入、保存结果和评价依据；不含原机环境、node_modules和约8.1GiB模型权重。普通网页验收无需权重，新录音推理按模型说明复制或下载。首次安装依赖需要联网，配置完成后查看保存结果无需外部模型接口。

本次三模式新推理：快速226.29s/RTF0.090、精细1054.54s/0.418、增强1502.13s/0.596；同参考CER依次7.46%、7.98%、7.96%。计时分母2521.04秒，评分按句起点<2333秒，输入预解码不计时；勿与历史最佳冻结输出混用。
