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
                    │ M5 metrics + export           │  Utterance[] → 指标/四类导出
                    └──────────────────────────────┘
```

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
| `ASRSegment` | `asr/base.py` | start, end, text, confidence, words | 句级识别结果（全局时间轴） |
| `Utterance` | `metrics/teaching.py` | index, start, end, text, speaker, confidence, is_question | 指标计算的最小单位 |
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

Gradio 单页：上传 → 指标卡 + 四张图（时间轴 / 语速 / 占比 / 互动密度）+ 转写表 + 下载。
图表由 `app/plots.py` 统一生成，与 `scripts/make_tables.py` 共用 `mpl_style`，
保证网页与报告图风格、数值一致。

## 4. 评测口径（`evaluate/`）

| 指标 | 实现 | 关键约定 |
|---|---|---|
| DER | 10 ms 帧级，匈牙利算法求最优说话人映射 | denominators 为参考语音帧；collar=0；参考重叠区默认排除并单独报告 `overlap_ratio` |
| 边界 F1 | 边界点 ±200 ms 一对一贪心匹配 | 同时报告 `mean_abs_error_ms`、`p95` |
| CER | 字符级 Levenshtein，去标点/空白/大小写 | 返回 sub/del/ins 分解 |
| cpCER | 按说话人拼接后求编辑距离之和 / 参考总字数 | 说话人映射取最小归一化代价（匈牙利）；未匹配说话人按全删除计 |
| 段 IoU | 每个参考段与假设段的最大 IoU ≥ 0.5 视为匹配 | 作为边界 F1 的补充 |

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

## 6. 依赖与降级策略

| 依赖 | 缺失时的行为 |
|---|---|
| ffmpeg / ffprobe | 直接报错（这是硬依赖） |
| torch / funasr / modelscope | `vad.backend=fsmn`、`speaker.backend=campplus`、`asr.backend=paraformer` 报错并提示安装命令 |
| gradio | 网页端不可用，命令行与实验脚本不受影响 |
| soundfile | 仅 `make_noisy_variants` 读非 wav 时用到，主链路不依赖 |

核心链路（能量 VAD + MFCC 声纹 + 谱减）只依赖 numpy/scipy/PyYAML/matplotlib，
在没有 GPU、没有外网的环境下也能完整跑通，便于助教复现。

## 7. 扩展点

- **新增 ASR 后端**：实现 `transcribe()` 协议并在 `get_backend` 注册，指标与导出层零改动。
- **新增指标**：在 `compute_metrics` 中追加字段即可自动进入 `metrics.json` 与网页端。
- **新增实验**：在 `scripts/run_experiments.py` 的 `EXPERIMENTS` 中增加变体覆盖项，
  表格由 `make_tables.py` 自动生成。
- **替换聚类**：`cluster_speakers` 只依赖 `(emb, durations)`，谱聚类/K-Means 可作为 E2 的第三组对照。
