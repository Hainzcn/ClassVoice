# 课堂录音自动分段与结构化标注系统

《数字语音处理》课程结果性考核（实践创新类）项目代码包。

输入一段 20–90 分钟的单通道课堂录音，输出带说话人标签与毫秒级时间戳的转写文本、
结构化教学指标（讲授/互动/沉默时长占比、语速曲线、提问密度）与可交互的网页界面。

技术主线是 **端点检测 → 说话人日志 → 语音识别 → 指标映射** 的级联流水线，
并在三个环节各设置一项可独立消融的改进：

| 改进点 | 位置 | 核心思路 | 对应实验 |
|---|---|---|---|
| A 受说话人切换点约束的自适应分块 | `src/segment/chunker.py` | VAD 区间为单元，切点落在能量极小值/换人处，块长约束 15–40 s | E1 |
| B 分层说话人聚类与短段二次分配 | `src/speaker/cluster.py` | 长段（≥3 s）主聚类定中心，短段按余弦相似度二次分配，低相似度标 unknown | E2 |
| C 增强前端的按需门控 | `src/enhance/gate.py` | 按分段 SNR 决定是否谱减，并以识别置信度做一致性回退 | E3 / E4 |
| D 强制对齐层（可关闭） | `src/alignment/` | 在 ASR 时间戳基础上做音频接地微调，失败留痕回退，不改文本 | E7 |
| E 重叠语音检测与降级归属 | `src/speaker/overlap.py` | 检测齐读/抢话区段，重叠区内不强行指派单一说话人 | E8 |
| F 统一可替换后端 | `src/backends/` | 后端注册表 + 能力描述，配置驱动，pipeline 无硬编码分支 | E9 |
| G 部署优化 | `src/runtime/` | ASR 批处理、FP16、缓存、显存管理与峰值统计 | E10 |

---

## 1. 快速开始

```bash
# 1) 环境：直接用本机已有的 conda 环境 torch（Python 3.10.20 + torch 2.6.0+cu124，CUDA 可用）
conda activate torch
pip install -r requirements.txt
# 模型权重已放在项目内 models/modelscope（约 1.9 GB），已通过用户环境变量
# MODELSCOPE_CACHE=A:/programs/works/7/models/modelscope 指向，无需重新下载
#
# 端到端分人实验（P1）另需一份权重，从 ModelScope 直连拉，无需代理：
#   python -m modelscope.cli.cli download --model OpenMOSS/MOSS-Transcribe-Diarize \
#     --local_dir models/modelscope/models/OpenMOSS--MOSS-Transcribe-Diarize   # 1.82 GB
#
# P2 识别主干对比（`asr.backend=qwen3_asr`）另需两份权重。注意必须是 **-hf** 后缀的仓库：
# 不带后缀的是 qwen-asr 包格式（config 为 thinker_config 嵌套），transformers 读不进去。
#   python -m modelscope.cli.cli download --model Qwen/Qwen3-ASR-0.6B-hf \
#     --local_dir models/modelscope/models/Qwen--Qwen3-ASR-0.6B-hf            # 1.5 GB
#   python -m modelscope.cli.cli download --model Qwen/Qwen3-ForcedAligner-0.6B-hf \
#     --local_dir models/modelscope/models/Qwen--Qwen3-ForcedAligner-0.6B-hf  # 1.8 GB（字级时间）

# 若要从零建独立环境（不推荐，torch 需另装 cu124/cu126 轮子）：
#   conda create -n csr python=3.10.11 && conda activate csr
#   pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124

# 2) 生成一段 4 分钟合成课堂录音（无需任何数据与模型）
python scripts/make_synthetic_classroom.py \
    --out data/synthetic --name classroom --duration 240 --speakers 3 --snr 16

# 3) 端到端处理
python scripts/run_pipeline.py --audio data/synthetic/classroom.wav

# 4) 单元测试 + 集成测试
python -m pytest tests -q
```

输出目录（默认 `outputs/<音频名>/`）包含：

| 文件 | 内容 |
|---|---|
| `transcript.srt` / `.json` / `.txt` / `utterances.csv` | 带说话人与时间戳的转写（四种格式） |
| `transcript_optimized.*` / `utterances_optimized.csv` | 启用 LLM 语义校正后单独生成的优化版；不会覆盖原始转写 |
| `metrics.json` | 全部结构化指标 + 元信息 + 质量指标 |
| `speakers.csv` | 按说话人的汇总表 |
| `diarization.rttm` | 说话人时间轴（标准 RTTM，可直接送 md-eval） |
| `chunks.json` | 分块明细（块长、切分原因、SNR、是否增强、回退决策） |
| `units.json` | VAD 单元与说话人标签（诊断用） |
| `vad.json` / `asr_segments.json` | VAD 区间与 ASR 句级中间时间轴（诊断用） |
| `timeline.json` | 时间轴矩阵（可视化数据源） |
| `config_used.json` | 本次运行完整配置（复现依据） |
| `run.log` | 运行日志 |

## 2. 常用命令

```bash
# 指定实验配置并临时覆盖参数
python scripts/run_pipeline.py --audio lesson01.m4a \
    --config configs/E1_adaptive.yaml --set enhance.mode=none

# 有参考标注时顺带计算 DER / cpCER
python scripts/run_pipeline.py --audio data/synthetic/classroom.wav \
    --ref-rttm data/synthetic/classroom.rttm \
    --script data/synthetic/classroom.script.json

# 独立多层时间轴：分析指定原始时间区间并生成 PNG（PowerShell）
python scripts/visualize_pipeline.py `
    --audio lesson01.m4a `
    --start 50 --end 70 `
    --config configs/base.yaml `
    --out outputs/lesson01_50_70_timeline.png

# 已有运行目录时跳过推理，直接绘图
python scripts/visualize_pipeline.py `
    --audio lesson01.m4a `
    --start 50 --end 70 `
    --run-dir outputs/lesson01_50_70 `
    --out outputs/lesson01_50_70_timeline.png

# 批量实验（E1–E6）
python scripts/run_experiments.py --exp E1 --data data/real

# 生成不同 SNR 的加噪数据（E4）
python scripts/make_noisy_variants.py --in data/real --out data/noisy --snr 0,5,10,15

# 由实验指标生成报告表格与图表（禁止手工抄录数值）
python scripts/make_tables.py

# 真实录课批量测试（四份 mp3，每份取首尾两片各 10 min，汇总成报告）
python scripts/run_lecture_test.py --all --chunk-s 600 --chunks-per-file 2 \
    --set vad.backend=fsmn --set speaker.backend=campplus \
    --set asr.backend=paraformer --set asr.device=cuda
#   -> reports/lecture_test.md 与 reports/lecture_test.json（数值由脚本生成）

# 用人工真源评价任意一次运行（CER / 提问 P-R / 角色正确率 / 断句 / 话轮）
python scripts/annot_to_ref.py                       # 标注表 -> 真源（一次性）
python scripts/align_ref.py --run outputs/xxx        # 真源对齐到该次运行的逐字时间戳
python scripts/eval_vs_ref.py --run outputs/xxx --ref annot/L5_erquan/ref_aligned.json
python scripts/compare_runs.py reports/eval_A.json reports/eval_B.json --out reports/opt_compare.md

# 精校真源上的文本口径（不依赖时间轴，跨版本比较用这一套）
python scripts/eval_plain_ref.py --run outputs/xxx --ref annot/L6_congcong_标注_简表.txt
python scripts/eval_cpcer.py   --run outputs/xxx --ref annot/L6_congcong_标注_简表.txt
python scripts/make_audit_table.py          # 逐行评审 HTML（对/判错/并句致错/漏句四色）
python scripts/summarize_plain_eval.py      # 多版本汇总

# 端到端分人轨道（P1，MOSS-Transcribe-Diarize）：一次解码同时给时间/说话人/文本
python scripts/run_mtd.py --audio data/lecture/L6_congcong.mp3 --out outputs/l6_mtd \
    --hotwords "朱自清, 匆匆, 一去不复返"
#   -> 产物与主链同口径，可直接用上面两条评审命令；整课约 13 min、显存 4.7 GB
#   -> 文本默认取 mtd.align_run 指向的主链运行（字级时间戳落段），也可 --set mtd.text_backend=mtd
#   -> 跑完会落 mtd_raw.json（合并前的真原始段）；调参时 --reuse 该目录，26 s 一轮
python scripts/run_mtd.py --audio data/lecture/L6_congcong.mp3 --out outputs/l6_mtd_p1b \
    --reuse outputs/l6_mtd_fresh --set mtd.resplit=true

# 网页端（旧版 Gradio 回退入口）
python -m src.app.webapp --config configs/base.yaml
# 打开 http://127.0.0.1:7860
#   端口被旧进程/Windows 保留区间占用时自动顺延（会打印实际端口）；
#   要强制失败而不是顺延，加 --strict-port
#   「历史结果」页直接读 outputs/ 下已有运行，秒开（指标卡 + 四图 + 转写表 + 下载）
#   「新分析」页上传音频现场处理，40 分钟课约 3 分钟
#   「高级设置：模型配置」里可开两轮语义校正、填 Base URL / 模型名 / API Key / 思考强度

# 新版 TypeScript 工作台（推荐）
conda activate torch
uvicorn src.app.api:app --host 127.0.0.1 --port 8000
cd frontend
npm install
npm run dev
# 打开 http://127.0.0.1:5173
```

> **API Key 安全**：网页端填的 Key 只写进本进程的环境变量 `CSR_WEBAPP_SEMANTIC_KEY`，
> 运行结束立即清除；不写 yaml、不写 `.env`、不进 `config_used.json` / `metrics.json` /
> `review_log.json`，页面也不回显。密钥相关的文件（`.env`、`*.key`、`configs/local*.yaml`）
> 已在 `.gitignore` 里拦掉，测试里也有一条"跑完搜产物目录搜不到 Key"的断言。
> 若要用环境变量而不是界面输入，配置里只写变量名：`semantic.api_key_env: OPENAI_API_KEY`。

> 调试提示词：`--set semantic.prompt_dump_dir=work/prompt_dump_X` 会把每次调用的
> `*.system.txt` / `*.user.txt`（真实 provider 收到的上下文）/ `*.payload.json`
> （等价结构化形式）落盘，另附 `_manifest.json` 说明调用次数与 provider。

> 思考强度：`semantic.reasoning_effort = off | low | medium | high`，
> 由 `semantic.reasoning_style` 决定字段形态（`auto` 按 base_url/模型名猜）。
> `openai` → `reasoning_effort`（同时省略 temperature，o 系只接受默认值）；
> `deepseek` → `thinking.type=enabled`（只有开关）；`qwen` → `enable_thinking` + `thinking_budget`；
> `vllm` → `chat_template_kwargs.enable_thinking`。`off` 时一个推理字段都不发。

> 历史结果页默认只列「主结果」（排除 E1–E5 对照与 10 分钟切片实验）；
> 范围可切到「完整课程」或「全部运行」。`simulated=true`（mock 后端）的运行
> 与 `outputs/app/`（网页端临时上传）不会出现在列表里。

### 用人工标注复核说话人话轮

以相同音频分别运行正常流程和独立声学时间轴。后者使用 CAM++ 在 VAD 区间内复核换人，另存 `diarization_acoustic.rttm` 供检查。

```powershell
python scripts/run_pipeline.py --audio data/lecture/L6_congcong_50pct.mp3 --out outputs/l6_baseline --no-intermediate
python scripts/run_pipeline.py --audio data/lecture/L6_congcong_50pct.mp3 --out outputs/l6_acoustic --no-intermediate --set speaker.timeline.enabled=true
python scripts/eval_annotated_turns.py annot/L6_congcong/ref.json outputs/l6_baseline outputs/l6_acoustic
```

评测使用有明确时间范围的人工标注，报告角色正确、错分、未确定和未覆盖的时长占比。话轮匹配默认容差为 0.5 秒。

《匆匆》可用 `--config configs/L6_boundary_review.yaml` 加载常见课文词的字形修正。该表只作用于边界复核合并的简短问句。

同一识别片段里的换人位置有偏移时，可用 `--set metrics.boundary_review.speaker_seam_decode=true` 启用局部重识别。《匆匆》的配置已打开此项。它比较边界两侧的声纹，用重叠音频窗核对接缝文字，并用 SenseVoice 的 CTC 时间戳独立复核。采纳结果写入 `metrics.json` 的 `quality.boundary_review`。

## 3. 目录结构

```
configs/          基线配置与 E1–E6 实验配置（只写差异项）
src/
  preprocess/     M1 解码、重采样、响度归一化、静音裁边、STFT
  segment/        M2 VAD（能量/ZCR、FSMN 适配）与自适应分块（改进点 A）
  speaker/        声学特征、声纹嵌入（MFCC 超矢量 / CAM++）、分层聚类（改进点 B）、RTTM、
                  独立声学时间轴（timeline.py）与接缝重识别（boundary_decode.py）
  enhance/        改进点 C：SNR 估计、谱减、门控与回退判据
  asr/            识别后端抽象（mock / Paraformer / Whisper）与句级片段结构
  mtd/            端到端分人轨道（parse 解析 / backend 滑窗 / merge 标签归并 / resplit 段内切分 / pipeline 编排）
  alignment/      改进点 D：强制对齐（asr_timestamp / acoustic / ctc）
  backends/       改进点 F：后端注册表、能力描述、设备与许可证元信息
  runtime/        改进点 G：内容寻址缓存、批处理、显存与峰值统计
  metrics/        M5 结构化指标、短话轮边界复核（boundary_review.py）与四类导出
  semantic/       两轮 LLM 语义校正（全局审查 -> 本地筛选 -> 局部校正 -> 约束重组）
  evaluate/       DER、CER、cpCER、边界 F1、重叠评测、扩展实验统一打分
  app/            M6 Gradio 页面与统一绘图风格
  pipeline.py     六层编排（含耗时、RTF、显存记录、对齐/重叠/可追溯元信息）
scripts/           数据生成、单条流水线、批量实验（E1–E11）、制表、对齐基准与诊断
tests/             单元/集成测试（pytest，200 条）
tools/mdreport/    md → DOCX 排版工具（最终报告交付用）
docs/              全部文档
  PLAN.md          项目计划书
  ARCHITECTURE.md  架构、数据流、算法细节
  OPTIMIZATION_LOG.md  说话人分类、断句与漏识别补偿的已实现优化记录
  PIPELINE_VISUALIZATION.md  多层流水线时间轴可视化用法与数据层说明
  INTERFACES.md    模块接口契约
  EXPERIMENTS.md   实验矩阵与结果口径
  PROGRESS.md      进度记录（按日期倒序）
  NEXT_STEPS.md    交接用的下一步工作方向
  RELATED_WORK.md  相关工作与开源项目调研
  course/          课程原始要求（考核方案、报告模板）
annot/             人工标注与真源（入库）
  L5_erquan_标注.xlsx   教师逐句精校的标注表（说话人 / 文本 / 是否提问）
  L5_erquan/            由标注表生成的评测真源：ref.json / ref.rttm / ref.txt
  L6_congcong/          L6 真源：ref.json（302 段，带时刻）/ ref.txt / phone_ref.json（手机转写）
  L6_congcong_标注_简表.txt/.html   逐行精校的纯文本结构表（314 行，1=老师 2=学生，无时间戳）
data/              数据挂载点（不入库）；lecture/ 存 L1–L6 六份实录素材
outputs/           流水线产物（不入库）
reports/           跑测与 A/B 对比结果（入库，文档引用其数值）
work/              临时调试中间产物（不入库）
```

## 4. 模块状态

| 模块 | 状态 | 说明 |
|---|---|---|
| M1 预处理 | ✅ 可用 | ffmpeg 解码任意容器，无需 soundfile |
| M2 端点检测 | ✅ 可用 | 能量/ZCR 自适应门限；FSMN-VAD 已用真实音频验证 |
| M2 自适应分块 | ✅ 可用 | 改进点 A 完整实现，含固定窗基线 |
| M3 声纹与聚类 | ✅ 可用 | MFCC 统计量嵌入（零依赖）+ CAM++（192 维，已实测）；改进点 B 完整实现 |
| M4 识别 | ✅ 可用 | Paraformer-large 已实测（逐字时间戳 + 聚句 + 标点）；mock 用于无模型联调 |
| 改进点 C | ✅ 可用 | 谱减 + 门控 + 置信度回退 |
| 改进点 D 强制对齐 | ✅ 可用 | `alignment.enabled` 控制；acoustic 已实测（起点位移 23.9 ms），失败留痕回退 |
| 改进点 E 重叠语音 | ⚠️ 实验性 | 启发式检测 + 降级归属可用；pyannote 路径需权重与许可确认；默认关闭 |
| 改进点 F 后端注册表 | ✅ 可用 | 7 类后端统一 `BackendSpec`（含许可证），配置驱动，无 mock 静默回退 |
| 改进点 G 部署优化 | ✅ 可用 | ASR 批量、FP16、内容寻址缓存、显存峰值与 offload；缓存默认关闭保证基线可复现 |
| M5 指标 | ✅ 可用 | 时长结构、语速、提问、静默、应答延迟、话轮切换、重叠归属 |
| 语义校正（两轮 LLM） | ⚠️ 实验性 | `src/semantic/`：第一轮全局审查只报问题、本地筛选、第二轮局部校正（keep/relabel/split/clean/uncertain）、约束校验失败即回退；`semantic.enabled` 默认关闭，mock provider 仅用于联调 |
| M6 网页端 | ✅ 可用 | Gradio 6.32 实机验证（构建、启动、处理、四图渲染） |
| 边界复核与接缝重识别 | ✅ 可用 | `metrics/boundary_review.py`：独立声学时间轴 + 短话轮复核；`speaker/boundary_decode.py`：换人边界局部重识别（L6 配置启用，默认关闭） |
| 端到端分人轨道（P1/P1b） | ⚠️ 可选 | `src/mtd/`：MOSS-Transcribe-Diarize 一次解码出时间/说话人/文本，文本默认走两遍法 `align`（取主链字级时间戳）；`resplit` 按段内停顿+声纹把"师问生答"切开。L6 行级角色 88.4%、并句致错 23、CER 4.64%、cpCER 80.6%（主链 84.7 / 33 / 4.10 / 82.3）；RTF 0.33、显存 4.7 GB。`mtd.enabled` 默认关闭 |
| 评测 | ✅ 可用 | DER（含三项分解 + excluding/including 双口径）、CER、cpCER、边界 F1、IoU、重叠 P/R/F1；另有不依赖时间轴的文本口径（文本锚定、分角色拼接字面准确率、非并句行正确率） |
| 实验脚本 | ✅ 可用 | E1–E6 编排/汇总/制表；E7–E11 扩展实验与报告生成 |

## 5. 模型获取（国内源）

```bash
# 主选型：Paraformer-large + FSMN-VAD + CAM++
#   GPU（推荐，RTX 4060 Laptop；本机实测 cu126 轮子可用）
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126
#   无 GPU 时可装 CPU 版先把流程跑通（RTF 约 0.7，仅适合调试）
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu

pip install funasr modelscope addict simplejson sortedcontainers datasets

# 首次运行自动从 ModelScope 下载权重到 ~/.cache/modelscope（约 900 MB）
python scripts/verify_backends.py --audio data/real_sample/demo_asr.wav --all
```

实测环境（2026-11-18，GPU 版）：

| 组件 | 版本 | 说明 |
|---|---|---|
| torch | 2.14.1+cu126 | RTX 4060 Laptop / 8 GB 显存实测通过 |
| funasr | 1.4.27 | 三个模型统一经 `AutoModel` 加载 |
| modelscope | 1.40.3 | 仅用于取权重，`pipelines` 接口不适用（见下） |
| gradio | 6.32.0 | theme 需在 `launch()` 传入 |

> **适配器已按实测返回值实现，注意以下几个坑**（换版本后请重跑 `verify_backends.py`）：
> 1. Paraformer 的句级时间戳要传 `pred_timestamp=True`，`sentence_timestamp=True`
>    在 funasr 1.4.27 + iic 权重上只返回 `{key, text}`，没有时间信息。
> 2. FSMN-VAD 与 CAM++ 用 `funasr.AutoModel`，不要用 `modelscope.pipelines`：
>    VAD 的 pipeline 入参格式脆弱；speaker_verification pipeline 是"两段是否同人"
>    的判决接口，单段输入会返回 `No similarity score output`。
> 3. CAM++ 取嵌入用 `generate(input=..., output_emb=True)`，返回 `spk_embedding`(1,192)。

切换后端只需改配置，无需改代码：

```yaml
vad:     { backend: fsmn }
speaker: { backend: campplus }
asr:     { backend: paraformer }
```

## 6. 重要约定

1. **mock 后端不等于实验结果。** 使用 `asr.backend=mock` 时，`metrics.json` 里
   `meta.simulated=true`，`run_experiments.py` 默认拒绝运行（需显式 `--allow-mock`）。
   所有 mock 数值仅用于验证代码路径，**不得写入报告**。
2. **配置驱动。** 任何阈值都应写进 `configs/*.yaml`，代码内不新增硬编码。
3. **结果可追溯。** 报告中的每个数字都应能对应到 `exp/` 下的一次运行记录
   （`config_used.json` + `metrics.json`）。
4. **数据合规。** `data/`、`outputs/`、`exp/` 不入库；自采录音需取得授课教师授权并做脱敏。

## 7. 已知限制

- **真实录课实测（112 min，12 片）**：整体 RTF 0.067（挂 CT-Punc 后）、显存峰值 2083 MB，
  R5/R6 达标；但四份素材均为单向讲授（无学生应答、无重叠），学生短段分配与换人切分
  仍需真实课堂录音验证。详见 `docs/PROGRESS.md` 与 `reports/lecture_test.md`。
- **互动课堂实测（80.8 min，2 节公开课）**：L5 判 2 人（教师 56.8% / 学生 43.2%、
  提问 0.27 次/分、应答延迟 1.66 s），L6 判 4 人（末 3 分钟是非课堂旁白）、
  RTF 0.03、显存 3.4 GB——交互类指标首次拿到合理数值。
- 句子边界依赖 `asr.punc_model`（CT-Punc）：关掉它则退回按停顿硬切，会在词中间断开
  （"这三个区域特。/ 别发射区和集电区功。"），主客观质量都明显下降；代价是 RTF 0.025 → 0.067。
- 说话人日志评测口径排除重叠语音（按 PLAN 风险 P3 处理），重叠段计入 MISS，
  `metrics.json` 中单独报告 `overlap_ratio`。
- 能量 VAD 在 0–5 dB SNR 下性能急剧下降（E4 已验证），正式实验应切换 FSMN-VAD。
- 提问检测是规则启发式（问号、疑问语气词、疑问词 + 长度约束），不做语义判定；
  已加「设问过滤」（提问后 1 s 内接着说 = 没让出话轮），单向讲授素材上 3.8 → 0.28 次/分。
  **但在互动课堂上会误删真提问**：两节公开课人工核对，被剔除的 15 条里 6 条是真提问
  （学生随后作答），精确率 60%。根因是说话人标签在短句上不稳，把「教师问 + 学生答」
  判成了同一人；`metrics.split_at_turn` 可缓解但实测代价相当，默认关闭。
- 互动课堂的说话人日志是当前主要瓶颈：12% 的句子其标签与声纹自身判断冲突，
  而讲授/发言占比按回合时长算，误差可能到 ±5 个百分点。
- 转写的时间戳精度受 ASR 后端限制；`mock` 后端的时间戳来自台词脚本，非真实识别。
- 语义校正层默认关闭，且 `semantic.provider=mock` 时只输出规则替身的结果
  （`metrics.semantic.simulated=true`），与 `asr.backend=mock` 同一口径，**不得写入报告**。
  真实 provider 需要 `OPENAI_API_KEY`（或指向兼容网关的 `semantic.base_url`），
  接上后仍应以 `review_log.json` 逐条抽查，不能只看"改了多少句"。
- LLM 校正始终在原始声学转写副本上运行。默认的 `transcript.*`、`metrics.json` 保留原始版本，
  优化结果写入 `transcript_optimized.*`、`metrics_optimized.json` 等独立文件；网页端历史结果和新分析均可切换显示版本。
- 网页端为单机单用户设计，未做并发与鉴权。

## 8. 文档

全部文档集中在 `docs/`：

- `docs/PLAN.md` — 项目计划书
- `docs/ARCHITECTURE.md` — 架构、数据流、算法细节、关键取舍与踩坑记录
- `docs/OPTIMIZATION_LOG.md` — 说话人分类、断句与漏识别补偿的已实现优化记录
- `docs/INTERFACES.md` — 模块接口契约（供 5 人分工并行开发）
- `docs/EXPERIMENTS.md` — 实验矩阵、运行方式、结果口径与现状
- `docs/UPGRADE_ROUTE.md` — 本机算力账本与后端升级路线（P0–P4，含可行性判断）
- `docs/PROGRESS.md` — 进度与待办
- `docs/RELATED_WORK.md` — 相关工作检索与开源项目对比
- `docs/course/` — 课程考核方案与报告模板（原始要求）

