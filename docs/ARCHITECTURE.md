# 系统架构与实现说明

本文档记录系统的结构、各层算法与关键取舍，供报告"3.1 系统总体设计 / 3.2 关键模块实现"
直接取材，也供组内并行开发时对齐口径。

---

## 1. 数据流

```
                    ┌──────────────────────────────┐
音频 (mp3/m4a/wav…) │ M1 preprocess                 │  ffmpeg 解码 → 16 kHz 单通道
                    │ 响度归一化 / 静音裁边          │  → float32 ndarray
                    └──────────────┬───────────────┘
                                   ▼
                    ┌──────────────────────────────┐
                    │ M2 segment.vad                │  SpeechRegion[]
                    │ 自适应门限能量/ZCR 或 FSMN-VAD │
                    └──────────────┬───────────────┘
                                   ▼
                    ┌──────────────────────────────┐
                    │ chunker.build_units           │  Unit[]（2–10 s 子单元）
                    └──────────────┬───────────────┘
                                   ▼
                    ┌──────────────────────────────┐
                    │ M3 speaker                    │  MFCC 超矢量 / CAM++
                    │ 嵌入 → 分层 AHC → 平滑        │  → Unit.speaker, Turn[]
                    └──────────────┬───────────────┘
                                   ▼
                    ┌──────────────────────────────┐
                    │ chunker.adaptive_chunks       │  Chunk[]（15–40 s，切点在
                    │ 受说话人切换点约束（改进点 A） │   静音/换人处）
                    └──────────────┬───────────────┘
                                   ▼
                    ┌──────────────────────────────┐
                    │ M4 enhance + asr              │  逐块：SNR → 是否增强 →
                    │ 门控谱减（改进点 C）+ 识别     │  识别 → 置信度回退
                    └──────────────┬───────────────┘
                                   ▼
                    ┌──────────────────────────────┐
                    │ alignment.apply（可关闭）      │  句/词级时间戳重对齐，
                    │ acoustic / ctc / asr_timestamp│  失败留痕并回退 ASR 时间戳
                    └──────────────┬───────────────┘
                                   ▼
                    ┌──────────────────────────────┐
                    │ speaker.overlap（可关闭）      │  OverlapRegion[]：重叠区
                    │ 双基频+谱平坦度 / pyannote     │  不强行指派单一说话人
                    └──────────────┬───────────────┘
                                   ▼
                    ┌──────────────────────────────┐
                    │ M5 metrics + export           │  Utterance[] → 指标/四类导出
                    │  + alignment.json/overlap.json│
                    └──────────────────────────────┘
```

对齐与重叠检测都在"识别之后、指标之前"，因此**不参与**分块与聚类的决策回路，
可以独立开关做 A/B（E7 只改对齐、E8 只改重叠），主链路行为不变。
所有后端由 `src/backends/registry.resolve_backends(cfg)` 统一构造（§6），
`pipeline` 里没有任何 `if backend == ...` 分支。

**为什么分块要放在聚类之后**：改进点 A 的切分依据是"说话人是否切换"，
而说话人标签来自 M3。因此实际执行顺序为 VAD → 单元 → 聚类 → 分块 → 识别。
聚类工作在 2–10 s 的 **单元** 上（不依赖分块结果），分块只影响识别与字幕，
两者解耦，可以各自独立消融（E1 只改分块，E2 只改聚类）。

## 2. 核心数据结构

| 结构 | 定义位置 | 字段 | 说明 |
|---|---|---|---|
| `SpeechRegion` | `segment/vad.py` | start, end, mean_energy_db | 一段连续语音 |
| `Unit` | `segment/chunker.py` | index, start, end, mean_energy_db, region_id, speaker | 分块与聚类的最小单元 |
| `Chunk` | `segment/chunker.py` | index, start, end, unit_indices, reason, speakers | 送入识别的一块音频；`reason` 记录切分理由（switch / long_pause / max_len / window / end） |
| `Turn` | `speaker/rttm.py` | start, end, speaker | 连续说话回合，可直接写 RTTM |
| `ASRSegment` | `asr/base.py` | start, end, text, confidence, words, word_spans, timestamp_source, alignment_confidence, alignment_fallback | 句级识别结果（全局时间轴） |
| `AlignmentResult` | `alignment/types.py` | characters, words, start, end, confidence, source, backend, fallback_reason | 一次对齐的完整产物；`characters` 拼接必须等于原文 |
| `OverlapRegion` | `speaker/overlap.py` | start, end, confidence, speakers | 检测到的重叠语音段；`speakers` 可多值 |
| `Utterance` | `metrics/teaching.py` | index, start, end, text, speaker, confidence, is_question, word_spans, timestamp_source, alignment_confidence, speakers, overlap_unresolved, attribution_confidence | 指标计算的最小单位 |
| `PipelineResult` | `pipeline.py` | 上述集合 + metrics + quality + timings + paths | 一次运行的完整结果 |

约定：**所有时间戳均为全局时间轴（秒，float）**，块内偏移在识别时由
`ASRBackend.transcribe(..., offset=chunk.start)` 统一加回，下游不再做时间换算。

## 3. 各层实现要点

### 3.1 M1 预处理（`preprocess/audio.py`）

- **解码**：`ffmpeg -f f32le` 直出 numpy，避免 soundfile 对容器格式的依赖。
  课堂录音常见 m4a/mp4（手机录制），此路径一致性最好。
- **响度归一化**：以 RMS 逼近 -23 dBFS，并把峰值限制在 -1 dBFS。
  目的不是"好听"，而是让 VAD 的绝对门限在不同录音电平下可比。
- **静音裁边**：按 25 ms 帧能量找出首尾活跃段，各留 0.3 s 余量，避免削掉起始辅音。
- **STFT/ISTFT**：自实现、含窗平方和归一化，供改进点 C 复用。

### 3.2 M2 端点检测（`segment/vad.py`）

帧长 25 ms / 帧移 10 ms，特征为帧能量（dB）与过零率。判决：

```
floor(f) = min( block_p10(f), global_p5 + 3 dB )
speech(f) = energy(f) > floor(f) + 8 dB 且 (zcr(f) ≤ 0.35 或 energy(f) > 门限 + 6 dB)
```

后处理顺序（**顺序敏感，见 5.1**）：
`中值滤波(5 帧) → 合并 gap < 400 ms → 剔除 < 150 ms → 两端补白 80 ms → 再合并`。

`fsmn` 后端通过 ModelScope pipeline 调用，接口与能量法一致，仅需改配置。

### 3.3 M2' 分块（`segment/chunker.py`，改进点 A）

```
1. 长区间再切：对时长 > max_subunit_s(10 s) 的 VAD 区间，从当前点向后
   每 10 s 在 ±2 s 窗口内找**能量极小点**作为切点，得到 2–10 s 的 Unit。
2. 贪心合并 Unit 成 Chunk：
   a. 下一单元使块长 > 40 s              → 以 max_len 结束；
   b. 块长 ≥ 15 s 且相邻单元说话人不同、
      间隔 ≥ 0.15 s                      → 以 switch 结束（优先）；
   c. 块长 ≥ 27.5 s（(15+40)/2）且间隔
      ≥ 1 s                              → 以 long_pause 结束；
   d. 否则并入。
```

因此每个块边界都落在静音中或换人处，**不会切断一个词**；这也是 E1 中
`boundary_inside_ratio`（边界落在语音内部的比例）固定窗为 1.00、自适应为 0.00 的原因。

### 3.4 M3 声纹与聚类（`speaker/`）

- **特征**：40 维 mel 滤波器组 → 20 阶 MFCC，丢弃 c0，取时间维均值与标准差
  拼成 38 维，L2 归一化（余弦相似度）。
- **为什么不做 CMN**：见 5.2，这是本项目踩过的最贵的一个坑。
- **改进点 B（`cluster_speakers`）**：
  1. 只用时长 ≥ 3 s 的段做 AHC（余弦距离、average linkage、distance 阈值 0.45）；
  2. 以长段簇心为模板，对剩余段计算余弦相似度，≥ 0.45 归入最近簇，否则标 `-1(unknown)`；
  3. 簇心距离 < 0.30 的簇合并，抑制过分割；
  4. 按类总时长降序重排标签（`spk1` 为讲授者），便于指标解读。
- **时间邻域平滑**（`smooth_labels_by_time`）：夹在两个同说话人回合之间、时长 <
  0.6 s 的孤立异类段改判为前后标签，专门对付"同一学生连续应答被切碎"。
- **RTTM**：`units_to_turns` 合并同人相邻单元（gap ≤ 0.35 s），丢弃 < 0.15 s 的碎片。

### 3.5 改进点 C（`enhance/gate.py`）

```
snr = p90(帧能量) 上分位均值 - p10(帧能量)
mode=full  → 无条件谱减
mode=gated → 仅 snr < 12 dB 时谱减
谱减：gain = clip(1 - 1.5·√N(f)/(M(f)+ε), 0.05, 1)，时频二维平滑抑制音乐噪声
一致性检查：增强后识别，若加权平均置信度 < 原置信度 - 0.02 → 回退原音频
```

门控与回退的决策全部写入 `chunks.json`（`enhance_applied` / `enhance_decision`），
报告中可直接统计触发率与回退率。

### 3.6 M4 识别（`asr/`）

统一协议：

```python
transcribe(audio: np.ndarray | str, sample_rate: int, offset: float = 0.0) -> list[ASRSegment]
```

- `paraformer`：FunASR `AutoModel` + `pred_timestamp=True` 取逐字时间戳，
  由 `asr/postprocess.tokens_to_segments` 按停顿（0.35 s）/长度（60 字）/
  句末标点聚成句，再用 `restore_punctuation` 规则化补 。/？。
  若配置了 `asr.punc_model`（CT-Punc），FunASR 会直接返回 `sentence_info`，走另一条分支。
- `whisper`：faster-whisper，句级时间戳 + `avg_logprob` 作置信度。
- `mock`：**台词脚本驱动的模拟器**，按块与台词的字符重叠比例截取并注入受控字错，
  置信度随输入 SNR 变化。仅用于联调与验证评测代码，输出带 `simulated=true`。

### 3.7 M5 指标（`metrics/teaching.py`）

| 组 | 指标 | 定义 |
|---|---|---|
| 时长结构 | `ratio_of_speech` | 该说话人回合总时长 / 全部语音时长 |
| | `speech_ratio` | 语音总时长 / 音频总时长 |
| | `silence.*` | 语音并集的补集，按 `silence_min_s=0.5` 过滤，含 count/total/longest/mean |
| 节奏 | `speaking_rate_cpm` | 有效字数（汉字+字母数字）/ 该说话人语音分钟数 |
| | `speaking_rate_series` | 按 30 s bin 聚合的语速曲线 |
| | `longest_monologue_s` | 最长连续回合 |
| 互动 | `n_questions` / `questions_per_min` | 问号、疑问语气词结尾，或含疑问词且句长 ≤ 40 字 |
| | `turn_switches` | 相邻语句说话人变化的次数 |
| | `mean_response_latency_s` | 教师提问结束 → 学生开口的间隔均值 |
| 质量 | `mean_confidence` / `low_confidence_ratio` | 识别置信度均值与 < 0.6 的占比 |

角色推断：`metrics.teacher_role=auto` 时取说话时长最长者为教师（课堂场景的稳健先验），
可改为 `spk1` 或 `none`。

### 3.8 M6 呈现（`app/`）

Gradio 单页，两个入口：

- **历史结果**（`app/runs.py`）：只读磁盘。扫描 `outputs/` 下所有含 `metrics.json`
  的运行，重建成指标卡 + 四张图 + 转写表 + 产物下载。不重新推理，切换一次运行
  是毫秒级；这是演示与事后复查的主路径。
- **新分析**（`app/webapp.py`）：上传音频 → `run_pipeline` 现场跑完整链路。

图表由 `app/plots.py` 统一生成，与 `scripts/make_tables.py` 共用 `mpl_style`，
保证网页与报告图风格、数值一致。

历史结果页有三条"不让列表骗人"的规则，都在 `discover_runs` 里：
`simulated=true`（mock 后端）跳过；`outputs/app/`（网页端临时上传，音频指向
gradio 临时目录，关页面即失效）跳过；`exp_/ab_/interact/tune_/chk_` 前缀标为
对照/调试，默认从「主结果」视图隐藏（36 套完整运行里大部分是 E1–E5 配置，
全列出来反而找不到最终版）。转写表多一列「标记」，重叠区写 `spk1|spk2`
并标「重叠」——这是重叠层"不强行指定单一说话人"在界面上的体现。

### 3.9 强制对齐层（`alignment/`，可关闭）

目的：把 Paraformer 的"逐字时间戳"换成**音频接地**的时间戳，让跨角色拆分与字幕
有可靠的词级边界。开关 `alignment.enabled`，默认关闭时行为与旧版逐字时间戳完全一致。

两条实现：

| backend | 做法 | 代价 | 适用 |
|---|---|---|---|
| `asr_timestamp` | 直接沿用 ASR 词/字时间戳，只做单调化与越界裁剪 | 0 | 基线、对照 |
| `acoustic` | 帧能量 soft activity → 在 `interval` 内受限地吸附到能量谷 → 相对 ASR 时间戳限幅 | CPU，极快 | 默认推荐 |
| `ctc_wav2vec2` | torchaudio `forced_align` + CTC 后验 | 需 wav2vec2 权重与词表 | 研究对照 |

三条硬约束：**不改文本**（字符拼接必须等于 `seg.text`，标点零宽）、**时间单调**、
**失败必须留痕**（`fallback_reason` → `timestamp_source="asr_timestamp"`）。
对齐只做"微调"不做"重分段"：位移上限 `alignment.max_shift_s` 内的调整才会被采纳，
超限即判为不可信并回退，避免把一句推离它真实的语音。

### 3.10 重叠语音（`speaker/overlap.py`，可关闭）

课堂里"齐读/抢话"很常见。旧版按单元硬聚类，重叠区会被强行判给某一个人，
并且污染该人的声纹。新增一层：先检测重叠区，再在重叠区内**降级归属**。

- 检测：双基频自相关峰（浊音重叠）+ 谱平坦度（清音/噪声重叠）启发式；
  或 `pyannote/overlapped-speech-detection`（需权重与许可确认）。
- 归属：重叠区内 `Utterance.speakers` 允许多值，`overlap_unresolved=true`，
  `attribution_confidence` 下调；**不**在重叠区里挑一个"最像"的人。
- 评测：`evaluate/overlap.py` 给出 overlap_ratio / duration / count / average、
  检测 P/R/F1，以及 DER 的 **excluding / including** 两个口径 + 重叠专属
  MISS/FA/CONF。关闭检测时所有重叠指标输出 `null` + 原因，不填 0。

### 3.11 两轮 LLM 语义校正（`semantic/`，可关闭）

**不改声学链路**是这一层的第一原则：VAD / 声纹 / 聚类 / ASR / 时间戳全部沿用原实现，
它只在最终 `Utterance` 列表上复核「标签是否与内容自洽」。开关 `semantic.enabled`
默认 `false`，关闭时**不调用任何模型、产物与改造前逐位一致**（有 A/B 单测）。

四步流程，模型只负责"指认可疑"，改不改由本地规则决定：

| 步骤 | 输入 | 输出 | 关键约束 |
|---|---|---|---|
| 第一轮 全局审查 | 整篇转写（长课按 `max_context_segments` 分窗，带 2 句上下文） | `segment_id` + 问题类型 + 候选角色 + 证据 + 优先级 + 建议动作 | 只报问题不重写；**允许返回空数组**（无需修改） |
| 本地筛选 | 第一轮问题清单 | 合并后的嫌疑区间 | 相邻问题合并、按优先级/角色冲突打分；高置信且无语义冲突**直接保留声学结果** |
| 第二轮 局部校正 | 嫌疑区间 + 两侧各 `context_segments` 句 | 每条动作 `keep/relabel/split/clean/uncertain` | relabel 只能落到已有说话人；split 只能落在词级时间戳边界 |
| 本地约束 + 重组 | 动作 + 原始句子 | 最终 `utterances` / `turns` / `metrics` / 导出 | 校验失败即回退；`original` 永不丢失 |

关键设计：

- **不新造说话人**：relabel 候选 = 声学已有说话人 ∪ 第一轮候选；`teacher/student/other`
  由 `build_role_map` 解析回已有说话人（教师 = 累计时长最长者，只用于解析别名，
  不参与指标计算），解析不出来即回退。
- **split 的时间不由模型给**：只接受 `split_word_index`，起止时间直接取词级时间戳，
  两段必须满足最短时长/字数，且拼回去要还原原文词序。
- **clean 只许删不许增**：`cleaned` 去标点后必须是 `original` 的子序列，删字比例
  ≤ `max_clean_delete_ratio`，超出即判为"改写"并回退。
- **双文本 + 三来源**：`Utterance.original / cleaned / text`（`text` 用哪一份由
  `semantic.text_mode` 决定），`decision_source ∈ {acoustic, semantic, manual}`，
  `needs_review` 标记回退/低置信/`uncertain` 的句子。
- **失败即降级**：provider 不可用、JSON 不合 schema、任意异常 → 整体回到声学结果，
  原因写进 `review_log.json`；语义层坏了不能拖垮主链路。
- **mock 不是结果**：`provider=mock` 时 `metrics.semantic.simulated=true` 并打日志警告，
  与 `asr.backend=mock` 同一口径，不得写入报告。

`review_log.json` 记录第一轮全部问题、合并后的区间、筛选保留原因、第二轮动作、
每条动作的 applied/kept/pending/reverted/uncertain 状态与回退原因，是复核这一层
唯一的依据。

### 3.12 边界复核与接缝重识别（`metrics/boundary_review.py`、`speaker/timeline.py`、`speaker/boundary_decode.py`）

这三处改动解决同一个问题的三个侧面：**换人处的时间与文字对不上**。前两层只改标签，
这一层允许在已有换人边界附近"重看一遍音频"，因此默认关闭或仅在 L6 配置启用。

| 模块 | 作用 | 开关 | 关键约束 |
|---|---|---|---|
| `speaker/timeline.py` | 独立声学时间轴：在 VAD 区间内以 CAM++ 滑窗复核换人点，产出 `diarization_acoustic.rttm` 供对照 | `speaker.timeline.enabled` | 只复核已有边界，不新造说话人；覆盖不足时显式标 `unknown`，不按最近回合硬分 |
| `metrics/boundary_review.py` | 短话轮复核：时长与词数双门限找候选，合并短问句，必要时做句内切分 | `metrics.boundary_review.enabled` | 只对"边界两侧各自 ≥ 最短时长"的候选生效；课文词表只作用于合并后的简短问句 |
| `speaker/boundary_decode.py` | 接缝重识别：比较边界两侧声纹，用重叠音频窗重解码接缝文字，再由 SenseVoice 的 CTC 时间戳独立复核 | `metrics.boundary_review.speaker_seam_decode` | 仅限已有换人点；新时间戳越过相邻句即放弃；簇心依赖已有标签，簇缺失时退回原标签 |

设计取向是"宁可漏，不可误"。放宽切分门槛会立刻把教师的一句拆成两半判给学生，
错误量翻倍；因此三层都只处理"已有边界"或"两侧都够长"的候选，整课效果见 4.4 节：
句内 A→B→A 的切分被修好，但无停顿的短应答仍会并入邻句（混人段里声纹不可分，见 5.12 补注）。

### 3.13 端到端分人轨道（`mtd/`，`mtd.enabled`，默认关闭）

P1 新增的并行轨道：用 MOSS-Transcribe-Diarize（0.9 B）一次解码同时给出
**时间 / 说话人 / 文本**，绕过 M2–M4 五层。动机不是"换更强的 ASR"，而是
本项目最大的错误来源是**段落里混了两个人**（见 5.12 补注）——联合解码从
结构上就不会产生"一句两人"。

| 模块 | 职责 | 关键约束 |
|---|---|---|
| `mtd/parse.py` | 解析 `[起始][Sxx]文本[结束]`，补缺失结束时间戳，同人相邻段合并 | 容忍 `00:12` / 裸标签 / 缺结束；合并阈值 `mtd.merge_gap_s`（默认 0.35 s），上限 25 s 防整段独白并成一句 |
| `mtd/backend.py` | 权重加载、5 min 滑窗（30 s 重叠）、复读检测与对半重跑 | 单窗 300 s（600 s 实测会复读）；输出撞 `max_new_tokens` 或尾部 20-gram 重复 ≥4 次即判复读，切半重跑，最多两级 |
| `mtd/merge.py` | 把每窗的局部标签（`S01…S15`）归并成全程 2 人 | 段级 CAM++ 余弦二聚类 → 标签级多数投票（份额 <0.7 退逐段）；簇按时长命名 `spk1`/`spk2`；无嵌入时按累计时长兜底 |
| `mtd/pipeline.py` | 编排与产物导出 | 产物与主链同口径（`transcript.json` / `utterances.csv` / `metrics.json` / RTTM），评测脚本不用改 |

进入方式：`mtd.enabled: true`（`run_pipeline` 开头直接转交，其余配置不变），
或直接跑 `scripts/run_mtd.py`。三条实测约束写在 `configs/base.yaml` 的注释里：
**5 min 窗**、**显存 4.7–5.2 GB（不能与 Qwen3-ASR 同进程）**、**必须归并标签**。
成本是 RTF 从 0.064 升到 0.33–0.38（整课 13–18 min）；网页端已是线程化任务，
不需要额外改异步。

**文本来源可换**（`mtd.text_backend`）。MTD 的文本质量不如 Paraformer（整篇 CER 12.7% vs 4.1%），
所以默认走两遍法 `align`：主链已把每个字对齐到时间轴（`alignment` 层产出的 `words`），
这里只做"按字的中点把字分给 MTD 的哪一段"。文字质量等于主链，说话人来自 MTD。
实测 L6：行级角色 85.9%（主链 84.7%）、并句致错 32（主链 36）、老师 91.0%（主链 85.3%）、
CER 4.64%（主链 4.10%）、cpCER 79.0%（主链 82.3%）。差在学生一侧——教师问句与学生短答
之间没有停顿时，MTD 仍吐成一整段，标签按多数给了老师（见 EXPERIMENTS 5.8）。

### 3.14 段内二次切分（`mtd/resplit.py`，`mtd.resplit`，默认开）

P1b 补的一层，只服务一个错误形状：MTD 把"老师提问 + 学生短答"吐进同一段，
整段只能有一个角色，学生那句就没了（P1 学生一侧 76.8% vs 主链 83.7%）。

| 模块 | 职责 | 关键约束 |
|---|---|---|
| `resplit.pick_pause` | 在段内字表里找**最长合规停顿**，返回切点下标 | 停顿 ∈ [0.3, 4.0] s；两侧各 ≥0.35 s 语音、≥2 字（防切出"对。"这种碎片）；浮点比较留 1e-6 容差 |
| `resplit.role_anchors` / `score_half` | 角色锚点（各角色嵌入均值）与半段打分 | 锚点来自归并后的标签，不重新聚类 |
| `resplit.decide_split` | 四个条件都满足才切 | 两半角色不同 + 两半余弦差 ≥0.08 + 到最近锚点余弦 ≥0.30 + 至少一半仍是原标签（否则是归并层标错，切一刀没用） |
| `resplit.resplit_on_pause` | 队列式多刀切分，逐轮批量取嵌入 | `mtd.resplit_max_depth`（默认 2）；文本按字边界分开、**不重新识别**，所以 CER 不变 |

**为什么可以放心切**：判定门全在声纹上，停顿只是找候选。放宽停顿下限到 0.25 s
一刀不多切（实测），说明门限不敏感，卡点在"换人处根本没有停顿"——学生接话太紧。
L6 实测 8 刀：行级角色 85.9% → 88.4%，cpCER 79.0% → 80.6%，学生角色 76.8% → 78.8%
（EXPERIMENTS 5.9）。

## 4. 评测口径（`evaluate/`）

| 指标 | 实现 | 关键约定 |
|---|---|---|
| DER | 10 ms 帧级，匈牙利算法求最优说话人映射 | denominators 为参考语音帧；collar=0；参考重叠区默认排除并单独报告 `overlap_ratio` |
| 边界 F1 | 边界点 ±200 ms 一对一贪心匹配 | 同时报告 `mean_abs_error_ms`、`p95` |
| CER | 字符级 Levenshtein，去标点/空白/大小写 | 返回 sub/del/ins 分解 |
| cpCER | 按说话人拼接后求编辑距离之和 / 参考总字数 | 说话人映射取最小归一化代价（匈牙利）；未匹配说话人按全删除计 |
| 段 IoU | 每个参考段与假设段的最大 IoU ≥ 0.5 视为匹配 | 作为边界 F1 的补充 |
| 文本锚定角色正确率 | 按字符双连字匹配最相似的系统句，再比对角色 | 不依赖时间轴；`scripts/eval_vs_ref.py` |
| 分角色拼接字面准确率 | 去标点后将该角色名下全部文字拼接，与真源同角色文本算字错率 | 不含断句；`scripts/eval_cpcer.py`。归属错误双倍计入 |
| 非并句行角色正确率 | 扣除"所配系统句含另一角色文本"的行后的行级正确率 | 度量分类本身；`scripts/eval_plain_ref.py` |

**口径选择原则**（4.4 节实测得出）：含配对结构的指标（分段级、行级）会把"切不开"
记成"判不准"，只宜作诊断；跨版本比较用不含断句的口径。真源必须独立于被评输出建立——
早期 L6 真源由一次旧运行的转写预填，残留错误与旧版本同向，曾使 CER 的跨版本排序反转。

## 5. 关键取舍与踩坑记录

### 5.1 噪声底估计不能用块内低分位数

初版按 2 s 分块取 10% 分位数作为噪声底。合成数据上 VAD 把连续语音切成 0.65 s 的碎片：
**全语音的块里，10% 分位数就是语音电平**，门限被抬到语音中位数之上。
改为 `floor = min(block_p10, global_p5 + 3 dB)` 后，240 s 课堂音频的边界 F1 从
不可用恢复到 1.00（合成数据，边界时间误差 ~70 ms）。

### 5.2 声纹超矢量不能做 CMN

初版对 MFCC 做倒谱均值归一化后再取均值/标准差。结果同人余弦相似度 0.999、
异人 0.983，聚类永远只出 1 个说话人。原因是 CMN 把时间均值清零，而**均值正是
声道谱包络（说话人主要线索）**的载体。改为"不做 CMN、丢弃 c0、保留均值+标准差"后，
同人 0.992 / 异人 0.271，AHC 在阈值 0.45 处稳定分出正确人数。
这一条对报告"3.2 关键模块实现"是有价值的负结果。

### 5.3 后处理顺序：先合并再剔除

初版先剔除 < 150 ms 的短区间、再按间隙合并。被剔除的短促成分原本桥接着两侧语音，
删掉后间隙变长、合并失效，反而把语音切得更碎。改成"先合并、后剔除"后碎片消失。

### 5.4 固定窗基线必然切断语音

E1 中 `boundary_inside_ratio`：固定 30 s / 60 s 窗口均为 1.00（所有边界都落在语音内部），
自适应分块为 0.00。这为改进点 A 提供了不依赖 ASR 的、可直接复核的证据。

### 5.5 效率

单线程、纯 numpy 下 4 分钟音频端到端约 1.3 s（mock 识别），RTF ≈ 0.005。
MFCC 嵌入与聚类是 CPU 主要开销；真实 ASR 才是瓶颈，需按 8 GB 显存分块流式推理。

### 5.6 真实后端的三个 API 坑（2026-11-18 实测）

| 现象 | 原因 | 正确做法 |
|---|---|---|
| Paraformer 只有 `{key, text}`，无任何时间戳 | `sentence_timestamp=True` 在 funasr 1.4.27 + iic 权重上不生效 | 传 `pred_timestamp=True`，拿逐字 `timestamp`（ms） |
| `modelscope.pipelines` 调 VAD 报 "expected Tensor as element 1" | pipeline 的入参被当作位置参数展开 | 用 `funasr.AutoModel(model=...).generate(input=wav_path)`，返回 `{'value': [[s_ms,e_ms],...]}` |
| CAM++ 返回 `No similarity score output` | `speaker_verification` pipeline 是"两段比对"接口 | 用 `AutoModel.generate(input=wav, output_emb=True)`，取 `spk_embedding`(1,192) |

另外 `modelscope.pipelines` 还依赖 `addict / simplejson / sortedcontainers / datasets`
这几个非强制安装项，缺失时导入报错、信息不直观——统一走 funasr 后即可绕开。

### 5.7 对齐器的"片段相对时间"必须加回 chunk 偏移（2026-11-20 实测）

`AcousticAligner` 内部在 `interval=(t_lo, t_hi)` 的切片上工作，所有能量帧下标都是
**片段内相对时间**。第一版直接把它们当成绝对时间写进 `AlignmentResult`，结果
真源 24 句里对齐层报告"起点平均位移 326598.8 ms"、下游切出 15 句幻觉。
修复只需在返回前 `start = round(t_lo + start_t, 3)`。修复后同一次运行的
起点位移降到 23.9 ms、句数 44/62 正常。

教训：任何"在切片上计算、返回全局坐标"的模块，都要有一条端到端位移断言
（本项目用 `alignment.json` 的 `mean_start_shift_ms` 做哨兵，> 1 s 直接可疑）。

### 5.8 对齐基准不能拿 ASR 段落当被测对象

第一版可控基准用"构造真值句 ↔ 覆盖它的 ASR 段落"算边界 MAE，两个对齐器拿到的是
**同一份段落**，指标必然完全相同（实测 3674.4 ms 一模一样）。这测的是 ASR 的分段
误差，不是对齐层。改法两条：

1. 边界取自**对齐后的首字/末字跨度**，两个变体才真正可比；
2. 只统计"一句真值 ↔ 一条 ASR 片段"的 **1:1 句**——ASR 把两句并成一条时，
   任何对齐器都不可能同时贴合两个构造边界，混进来只会污染指标。

同理，`silence_encroach_ratio` 在 ASR 已经把跨静音缝的句子合并时会天然偏高，
报告里必须和 1:1 配对句数一起读。

### 5.9 配置优先级：`backends.*` 不许盖掉实验文件里的显式设置

`backends.*` 段是为了统一后端选择入口，归一化时会写回旧键。第一版只要
`backends.overlap.name` 有值就无条件覆盖 `overlap.name`，结果
`configs/E8_overlap.yaml` 里写的 `heuristic` 被 base.yaml 的 `disabled` 吞掉，
E8 第三组"开着重叠检测"实际没开——**产物里 `overlap.json` 是 `enabled:false`**，
指标却和另一组一模一样，很容易被当成"重叠检测没效果"写进报告。

现在的优先级：**命令行 `--set` > 实验配置文件显式写出的旧键 > `backends.*`**。
`load_config` 把实验文件里的叶子键记进 `_file_keys`，`_apply_backend_overrides`
据此判断能不能覆盖。同类坑还有 `--set` 参数解析了却从没拼进 overrides——
现在有单测味道的最小验证：跑一次 `--exp E9 --set asr.backend=whisper` 看 `config_used.json`。

### 5.10 Paraformer 不能半精度，whisper 的 CUDA 要补 DLL 路径

| 尝试 | 结果 | 结论 |
|---|---|---|
| `torch.autocast("cuda", float16)` + FunASR | `attempt to get argmax of an empty sequence` | fbank 仍是 fp32，SANM 解码退化 |
| `model.model.half()` + 输入转 half 的 pre-hook | `expected scalar type Float but found Half` | 前端与模型 dtype 不联动 |

所以 `asr.precision=fp16/int8` 在 Paraformer 上直接抛 `BackendUnavailable`
（带原因与补救建议），**不静默降级成 fp32**——否则实验表会出现两行一模一样的
"fp16 组"，看起来跑过量化的，实际是 fp32 在跑。要低精度只能换
`asr.backend=whisper`（faster-whisper 原生 fp16/int8）或自己先量化。

另一个坑：faster-whisper 在这台机器上报 `unsupported device cuda:0`，
原因是 ctranslate2 找不到 cuBLAS/cuDNN。torch 的 wheel 里其实带着这些 DLL，
但不在 PATH 上；`src/asr/backends._add_torch_dll_dir()` 把 `torch/lib` 加进
DLL 搜索路径后 GPU 正常（L5 切片 RTF 0.09、峰值 1205 MB）。补一次仍失败才退 CPU，
并把原因写进 `spec.notes`。

### 5.11 `--config base.yaml` 会让后端静默退回 MFCC

做优化前后对照时，为了"不带任何实验覆盖"而显式传 `--config configs/base.yaml`，
整课只聚出 1 个说话人、分段级掉到 62.9%。原因是 `base.yaml` 自己写着
`speaker.backend: mfcc` 与 `vad.backend: energy`，归一化时它们被当作"文件显式写出的
旧键"，优先级高于 `backends:` 统一块，于是 CAM++ 与 fsmn-vad 被覆盖——**基线配置反而
成了最差的配置**。

这与 5.9 是同一机制的两面：5.9 防的是实验文件被 `backends.*` 吞掉，此处是 `base.yaml`
的默认值被当成实验意图。当前的处理是跑完核对 `config_used.json` 的
`_resolved_backends`，确认后端为 CAM++ 与 fsmn-vad；根治办法是删掉 `base.yaml` 里这
两行冗余默认值（或让归一化忽略"值与 `backends.*` 相同"的旧键）。所有跨版本对照都必须
先过这道检查，否则比较的是两套后端。

### 5.12 句内换人靠声纹判不了，只能靠帧级日志

"一句里两人说话"能不能就地切开再分别判角色，取决于句内声纹有没有分辨率。实测（L6）：

| 检验 | 结果 | 含义 |
|---|---|---|
| 师生簇心余弦 | 0.988 | 两个簇在嵌入空间几乎重合 |
| 整句级 margin（s1−s2） | 约 0.012 | 判别胜率 95% 但余量极薄，换一批句子即翻 |
| 0.9 s 滑窗逐窗差值 | 全程 ±0.03 内随机波动 | 没有台阶可循，最大跳变点与真实换人错开 1–3 s |
| 基频中位数 | 教师 264 Hz / 学生 271 Hz | 学生一侧是数十人混合，不构成单一音色 |

原因是"学生"这一簇本身是几十个嗓音的平均，质心被摊平成"什么都像"的一团。
因此本项目不做句内声纹二分，只做"有停顿的接缝重切"（3.12），并把无停顿换人
留给帧级 diarization。反面证据：把 `asr.sentence_pause_s` 由 0.55 降到 0.30，
CER 由 4.10% 降到 3.66%，但行级角色正确率由 84.7% 降到 81.2%——切细不等于判准。

**2026-11-22 补注（结论需收窄）**：上表的 0.012 是"每段到两簇心余弦差"的**最小值**，
来源是"段里混了两个人"——同一窗口用 MTD 切成单人段后，该统计量中位 0.43–0.45、
最差 0.155（`reports/mtd_smoke_总结.md` 第 4 节）。所以准确说法是：
**混人段落上声纹判不了；单人段落上判得开**。句内换人仍不该用滑窗去猜（那是切分问题），
但"切干净后能否判角色"已经答"能"。

## 6. 依赖与降级策略

| 依赖 | 缺失时的行为 |
|---|---|
| ffmpeg / ffprobe | 直接报错（这是硬依赖） |
| torch / funasr / modelscope | `vad.backend=fsmn`、`speaker.backend=campplus`、`asr.backend=paraformer` 报错并提示安装命令 |
| gradio | 网页端不可用，命令行与实验脚本不受影响 |
| soundfile | 仅 `make_noisy_variants` 读非 wav 时用到，主链路不依赖 |
| torchaudio（CTC 对齐） / wav2vec2 权重 | `alignment.backend=ctc_wav2vec2` 抛 `BackendUnavailable`，其余对齐方式不受影响 |
| pyannote / 重叠检测权重 | `overlap.name=pyannote` 抛 `BackendUnavailable`；启发式与 disabled 仍可用 |

降级原则（NEXT.md 硬约束）：**真实实验不允许静默回退 mock**。
缺依赖/缺权重一律抛 `BackendUnavailable(kind, name, reason, hint)`，实验脚本把它
记成 `status=unavailable` 并在报告里如实列出；只有配置显式 `asr.allow_mock=true`
时 mock 才可构造，且带 `simulated=true` 标记。

核心链路（能量 VAD + MFCC 声纹 + 谱减）只依赖 numpy/scipy/PyYAML/matplotlib，
在没有 GPU、没有外网的环境下也能完整跑通，便于助教复现。

## 7. 扩展点

- **新增 ASR/VAD/声纹/对齐/重叠后端**：在 `src/backends/` 对应 `build_*` 注册 +
  提供 `BackendSpec`，`pipeline` 与指标层零改动（不再需要改 `get_backend` 分支）。
- **新增指标**：在 `compute_metrics` 中追加字段即可自动进入 `metrics.json` 与网页端。
- **新增实验**：在 `scripts/run_experiments.py` 的 `EXPERIMENTS` 中增加变体覆盖项，
  表格由 `make_tables.py` 自动生成；扩展实验（E7–E11）在
  `scripts/run_extended_experiments.py`，报告由 `make_extended_reports.py` 汇总。
- **替换聚类**：`cluster_speakers` 只依赖 `(emb, durations)`，谱聚类/K-Means 可作为 E2 的第三组对照。
