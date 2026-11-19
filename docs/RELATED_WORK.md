# 相关工作与可借鉴实现

本文记录一次系统性检索的结果：**在动手改说话人日志之前，先看别人已经做到哪一步**。
每条结论都指向具体仓库与文件，凡采纳的技术都落到本仓库的代码位置，凡不采纳的都写明理由，
避免下次重复调研。

检索时间：2026-11-19。检索方式：GitHub 仓库搜索 + 代码搜索（`search_repositories` /
`search_code`），关键词覆盖中英文两条线：

```
classroom audio analysis teaching      classroom discourse analysis
speaker diarization pipeline           diarization classroom lecture multi-speaker
edu-convokit / teacher talk            teacher student role diarization
课堂教学 语音识别 / 教学 课堂 大模型 分析
```

---

## 1. 结论先行

这个方向**没有**现成的、可直接用的开源端到端系统。真正的空白在"音频 → 带说话人的结构化
转写"这一段：教学对话分析的成熟工具（Edu-ConvoKit）明确把 diarization 列为待办；
课堂音视频分析的仓库大多做的是人脸/考勤/专注度（视觉），音频只做能量或静音统计。

因此本项目的定位是成立的，但也意味着**关键环节必须自己验证**，能借的只是局部方法。
本次实际借用了三处，并全部补了测试。

---

## 2. 候选清单

| 仓库 | 星 | 定位 | 对本项目的价值 |
|---|---|---|---|
| [modelscope/FunASR](https://github.com/modelscope/FunASR) | 21.0k | 中文 ASR/VAD/标点/说话人日志工具链 | 已在本项目使用（Paraformer、FSMN-VAD、CT-Punc、CAM++） |
| [modelscope/3D-Speaker](https://github.com/modelscope/3D-Speaker) | 3.2k | CAM++/ERes2Net 与说话人日志 | 已是本项目声纹来源；聚类策略可对照 |
| [EduNLP/edu-convokit](https://github.com/EduNLP/edu-convokit) | 117 | NAACL 2024 教学对话分析框架 | **指标定义**可直接对齐，见 §3.1 |
| [m-bain/whisperX](https://github.com/m-bain/whisperX) | — | Whisper + 对齐 + diarization | **词级说话人归属**，见 §3.2 |
| [BUTSpeechFIT/DiariZen](https://github.com/BUTSpeechFIT/DiariZen) | 26 | WavLM + MSDD，当前开源 SOTA 之一 | 不采用，见 §4.1 |
| [puzzz21/EEND-teaching-quality](https://github.com/puzzz21/EEND-teaching-quality) | — | 课堂录音分角色 + 教学质量 | **教师/学生判定打分**，见 §3.3 |
| [dedemerve/DecisionTrees-AICFT-Assessor](https://github.com/dedemerve/DecisionTrees-AICFT-Assessor) | — | 混合课堂录屏的角色推断 | **文本线索 + 声纹融合**，见 §3.4 |
| [Hisham1404/Classroom-analyser](https://github.com/Hisham1404/Classroom-analyser) | — | 课堂录音分析 | 与 EEND 同类，实现更薄，仅作交叉印证 |

被排除的一类：`smart_classroom`（519★）等仓库虽然名字最像，但做的是**视觉**的专注度与
作弊检测，音频只用于"有没有人说话"，与本研究无关。

---

## 3. 已采纳的三处

### 3.1 指标口径：对齐 Edu-ConvoKit 的定义

Edu-ConvoKit（NAACL 2024 System Demo）把教学对话分析拆成 `preprocess / annotate / analyze`
三段，其 `annotator.py` 里有几条定义值得直接照搬：

- **talktime 支持三种计量单位**：`words` / `sentences` / `timestamps`。课堂场景应使用
  `timestamps`（真实出声时长），而不是字数——教师语速慢时用字数会低估其占比。本项目
  `per_speaker.duration_s` 已是时长口径，与之一致。
- **uptake 只统计"前一句学生、后一句教师"的相邻对**（`speaker1=学生, speaker2=教师`，
  输出二值）。本项目 `mean_response_latency_s` 目前是"教师提问 → 最近的学生开口"，
  口径不同但更贴合中文课堂的"应答延迟"语义，保留；若后续要报 uptake 指标，需按相邻句对重算。
- 其 README 的 *Future Extensions* 第一条即 **"Support transcription / diarization"**，
  说明该框架的输入是人工转写。这正面印证了本项目所处的空白位置。

### 3.2 逐字归属：从"中点命中"改为"重叠时长"（WhisperX）

`whisperx/diarize.py` 的 `assign_word_speakers()` 用区间树对**每个词**与说话人段求交集，
取交集时长最大者；段落说话人再由词投票得出。两个细节是我们之前缺的：

1. 词级归属，而非句级。一句横跨两人时，句级最大重叠只能二选一，必然错一半。
2. 落在所有说话人段之外时（`fill_nearest=True`）**回退到最近的段**，不返回空。

对应改动：`src/metrics/teaching.py` 的 `_labels()` 原来用"字的中点落在哪个回合"，
现在改为 `_turn_speaker_overlap()`（整段重叠时长），并新增 `_nearest_turn_speaker()` 做空档回退。

这一改动修的是一个真实 bug：回合之间只要有 0.3 s 换气，句内就会得到
`spk1 → None → spk1` 的假换人点，拆句逻辑恰好会挑中它下刀——这正是此前观察到
"「你的 / 第一感受」被从词中间切开"的成因（当时的归因是"声纹回合误判"，方向错了）。

修完重做 A/B（`reports/ab_split_at_turn.md`，各取前 20 min）：

| 课 | 拆句 | 语句 | 碎句 | 话轮切换 | 说话人归属均值 | 冲突率 |
|---|---|---|---|---|---|---|
| L6（4 人） | off | 72 | 3 | 28 | 0.731 | 26.4% |
| L6（4 人） | on | 81 | 3 | 34 | 0.767 | **18.5%** |
| L5（2 人） | off | 54 | 1 | 15 | 0.880 | 11.1% |
| L5（2 人） | on | 56 | 1 | 17 | 0.868 | 10.7% |

碎句数不增长、冲突率下降，`split_at_turn` 因此改为默认开启。

### 3.3 教师判定：从"说话最久"改为多信号加权（EEND-teaching-quality）

该仓库 `diarization/diarization_pipeline.py` 的 `EnhancedTeacherIdentifier` 用六项互补特征
加权打分，权重写在其 `Config` 里：

```
时长 0.30 / 字数 0.20 / 平均句长 0.20 / 长独白占比 0.15 / 提问密度 0.10 / 话轮连续度 0.05
```

本项目原来取"累计时长最长者"，在互动课堂里会翻车：小组活动时某学生可能讲到 40% 以上，
而说话人标签本身还有 10% 量级的错分。对应改动：新增 `score_speaker_roles()`，权重放进
`configs/base.yaml` 的 `metrics.role_weights`，并把每个说话人的特征值与得分写入
`metrics.json` 的 `role_scores` / `role_features`，使"为什么判他是教师"可复核。

额外加了一条中文课堂特有、且与声学特征正交的线索：称呼与组织语（"同学们""我们来看"
"请大家"），作为独立加分项（`metrics.teacher_lexicon_bonus`，默认 0.10），不挤占上述权重。
这一项按**相对命中率**归一，与时长/字数同口径——实测《二泉映月》教师 6.8% vs 学生 1.3%，
若按绝对值只差 0.0055 分，等于白加；归一后判定边际从 0.065 提到 0.141。

### 3.4 冲突显式化：记录归属来源与置信度（DecisionTrees-AICFT-Assessor）

该仓库 `scripts/speaker_role.py` 的 `merge_diarization_labels()` 除了给角色，还输出
`speaker_method` 与 `speaker_confidence`（按重叠比例分档）。启发的不是算法而是**习惯**：
说话人错分不要静默吞掉，要留下痕迹。

对应改动：`Utterance` 新增 `speaker_conf`（本句时长中真正属于该说话人的比例），
汇总指标新增 `speaker_conf_mean` 与 `low_speaker_conf_ratio`。这样"12% 的句子标签与
声纹判断冲突"从一句诊断结论变成了每次运行都可复现的数字。

它还有一条值得记的思路：`identify_teacher_cluster()` 用 `(文本线索命中数, 总时长)` 做
二元排序键——先用文本线索筛，再用时长兜底，比单纯比时长稳。这与 §3.3 的加权是同一思路
的两种写法，我们采用了加权版。

---

## 4. 明确不采用的

### 4.1 DiariZen：效果更好，但许可不允许

其在中文会议数据上的优势是明确的（DER，越低越好）：

| 数据集 | pyannote 3.1 | DiariZen-Large-s80 | DiariZen-Large-s80-v2 |
|---|---|---|---|
| AISHELL-4（中文会议） | 12.2 | 9.8 | 10.1 |
| AliMeeting far | 24.4 | 12.5 | **10.8** |
| AMI-SDM | 22.4 | 14.0 | 13.9 |

但模型权重是 **CC BY-NC 4.0（仅限非商业研究）**，仓库 README 专门写了一段合规说明，
明确"不授予商业许可"。本项目是要落地的教学产品，不能把地基建在这上面。
另外它自带完整的 pyannote 流水线，接入等于换掉整个 M3，代价与收益不成比例。

记录在此，是因为**如果将来只做研究/对比实验**，它是最值得引用的 SOTA 基线。

### 4.2 pyannote 全家桶（含 WhisperX 默认后端）

需要 HF token、模型条款带商用限制，且中文课堂（远场、单麦、混响）并非其训练分布。
我们已有的 CAM++ + AHC 链路在本机实测可用，换成 pyannote 只是把不确定性换了个地方。

注意：§3.2 借的是 WhisperX **分配说话人的算法**，不是它的 diarization 模型——这两件事
必须分开看，前者是纯几何逻辑，无许可证负担。

### 4.3 EEND 系列端到端模型

`EEND-teaching-quality` 的价值在它的**角色判定启发式**（已采纳），而不是它的 diarization。
EEND 类模型需要域内标注数据重训，我们手上只有 6 份无标注录课，做不了。

---

## 5. 检索中确认的空白

三点可以作为本项目"为什么值得做"的论据：

1. 教学对话分析工具（Edu-ConvoKit）**不做音频**，输入是人工转写。
2. 课堂 AI 仓库绝大多数在**视觉**侧（人脸、姿态、专注度），音频只做静音/能量统计。
3. 中文课堂的**说话人日志**没有公开基线；AISHELL-4 是会议场景，教室的远场、单麦、
   师生轮流发言、大量设问，与之差异很大。

这也意味着：**没有现成的 CER/DER 参考数字可以对标**，指标可信度只能靠内部一致性
（如 `speaker_conf`、拆句 A/B）和少量人工抽检来支撑。这一点已写入 `docs/PROGRESS.md`。

---

## 6. 参考

- Edu-ConvoKit: <https://github.com/EduNLP/edu-convokit>（NAACL 2024 Demo，
  [论文](https://arxiv.org/pdf/2402.05111.pdf)）
- WhisperX: <https://github.com/m-bain/whisperX>
- DiariZen: <https://github.com/BUTSpeechFIT/DiariZen>（ICASSP 2025，
  [论文](https://arxiv.org/abs/2505.24111)）
- EEND-teaching-quality: <https://github.com/puzzz21/EEND-teaching-quality>
- DecisionTrees-AICFT-Assessor: <https://github.com/dedemerve/DecisionTrees-AICFT-Assessor>
- 3D-Speaker: <https://github.com/modelscope/3D-Speaker>
- ClassMind（多模态课堂观察，论文 2509.18020，未开源实现）
