# 实验手册

本文件说明 E1–E6 的变量、运行方式、指标口径与当前状态。
**所有数值必须由脚本产出**，报告中的每个数字都应能在 `exp/` 下找到对应运行记录。

---

## 1. 实验矩阵

| 编号 | 变量 | 对照 | 目的 | 脚本 |
|---|---|---|---|---|
| E1 | 分块策略 | fixed30 / fixed60 / adaptive(A) | 分块对 CER、cpCER、边界质量的影响 | `--exp E1` |
| E2 | 聚类方式 | global / hierarchical(B) | B 对 DER 三项分解的影响 | `--exp E2` |
| E3 | 增强门控 | none / full / gated(C) | C 在混合噪声下的收益与回退行为 | `--exp E3` |
| E4 | 噪声鲁棒性 | 0/5/10/15 dB × {none, gated} | 性能随 SNR 的变化曲线 | `--exp E4` |
| E5 | 识别模型 | paraformer / whisper-small | 为 M4 选型提供依据 | `--exp E5` |
| E6 | 端到端效率 | 最优配置 | RTF、显存峰值、块数 | `--exp E6` |
| E7 | 时间对齐 | 原始时间戳 / acoustic 强制对齐 | 对齐是否真降边界误差（另配可控基准） | `run_extended_experiments.py --exp E7` |
| E8 | 重叠语音 | 关 / 启发式 / 启发式+词级分配 | 重叠检测对角色与互动指标的影响 | `--exp E8` |
| E9 | 后端替换 | fsmn/silero × paraformer/whisper × campplus/mfcc × 标点 | 各替代方案的 CER/许可/成本 | `--exp E9` |
| E10 | 部署优化 | b1 基线 / b2 批处理 / b3 +fp16 / b4 +缓存 | RTF、峰值显存、缓存命中 | `--exp E10` |
| E11 | 跨课泛化 | L5 冻结参数 → L6 | 参数迁移到另一节课的表现 | `--exp E11` |

E7–E11 的统一入口是 `scripts/run_extended_experiments.py`，配置在
`configs/E7_alignment.yaml` … `configs/E11_cross_lesson.yaml`，
报告由 `scripts/make_extended_reports.py` 生成（`reports/*.md`）。
硬约束：真实实验禁止 mock；后端不可用记 `unavailable` + 原因；指标不支持输出 `null`。

## 2. 数据准备

### 2.1 目录约定

```
data/real/
  lesson01.wav            # 或 mp3/m4a/mp4，脚本会用 ffmpeg 解码
  lesson01.rttm           # 参考说话人时间轴（DER）
  lesson01.script.json    # 参考台词（cpCER）：{"utterances":[{start,end,speaker,text}]}
  lesson01.vad.json       # 参考语音区间（边界 F1）：{"regions":[{start,end}]}
```

参考文件缺失时，对应指标为 `None` 而非 0，表格中显示为 `—`。

### 2.2 人工标注子集

按 PLAN 4.4：抽取 3 段各 20 min，标注说话人时间轴与文本；双人交叉、第三人裁决。
标注工具建议用 [ELAN](https://archive.mpi.nl/tla/elan) 或 `praat`，导出后转换成 RTTM：

```bash
# 手工整理为 turn 列表后写 RTTM
python -c "
from src.speaker.rttm import Turn, write_rttm
turns=[Turn(0.0,3.2,'spk1'),Turn(3.4,5.1,'spk2')]
write_rttm('data/real/lesson01.rttm', turns, file_id='lesson01')"
```

### 2.3 加噪数据（E4）

```bash
# 无噪声素材时用合成底噪（空调嗡声 + 宽带噪声 + 50 Hz 工频）
python scripts/make_noisy_variants.py --in data/real --out data/noisy --snr 0,5,10,15

# 有 ESC-50 时指定素材目录，噪声更接近真实教室
python scripts/make_noisy_variants.py --in data/real --out data/noisy --snr 0,5,10,15 \
    --noise-dir data/ESC-50/audio
```

输出文件名为 `<原名>_snr05.wav` 等，参考文件自动复制（时间轴不变）。

## 3. 运行

```bash
# 单组实验（默认 exp/E1）
python scripts/run_experiments.py --exp E1 --data data/real

# 附加全局覆盖（例如把 VAD 换成 FSMN）
python scripts/run_experiments.py --exp E1 --data data/real --set vad.backend=fsmn

# 生成表格与图
python scripts/make_tables.py
```

产物：

```
exp/E1/
  fixed30/classroom/{metrics.json, transcript.*, chunks.json, ...}
  fixed30/runs.json          # 逐音频指标
  adaptive/runs.json
  summary.json               # 聚合（均值/标准差）
  table.md                   # 可直接粘进报告
  run.log
reports/assets/table_E1.md|.csv, fig_E1.png
```

## 4. 指标口径速查

| 指标 | 定义 | 方向 |
|---|---|---|
| DER | (MISS+FA+CONF)/参考语音帧，10 ms 帧级，匈牙利映射 | 越低越好 |
| MISS / FA / CONF | 漏检 / 虚警 / 说话人混淆，均以参考语音时长为分母 | 越低越好 |
| CER | 字符级编辑距离 / 参考字数（去标点） | 越低越好 |
| cpCER | 按说话人拼接后的编辑距离 / 参考总字数 | 越低越好 |
| 分角色拼接字面准确率 | 1 − cpCER（同一角色名下的字与真源同类字直接比），归属错误双倍计入 | 越高越好 |
| 文本锚定角色正确率 | 按字符双连字匹配最相似系统句后比对角色，不依赖时间轴 | 越高越好 |
| 非并句行角色正确率 | 扣除"所配系统句含另一角色文本"的行后的行级正确率 | 越高越好；分类能力的口径 |
| 并句致错 / 跨角色并句 | 因一句内含两人而判错的行数 / 句子数 | 越低越好；切分能力的口径 |
| 边界 F1 | 边界点 ±200 ms 一对一匹配的 F1 | 越高越好 |
| boundary_inside_ratio | 块边界落在语音内部的占比（不依赖 ASR 的分块质量证据） | 越低越好 |
| RTF | 墙钟时间 / 音频时长 | 越低越好（R5 要求 ≤ 1/3） |
| enhance_ratio | 触发增强的块占比 | 仅描述性 |
| rollback_ratio | 触发增强后被回退的比例 | 仅描述性 |

## 5. 当前状态（2026-11-19 更新）

| 项 | 状态 |
|---|---|
| E1 分块策略 | ✅ **已出数**（见 5.2）：自适应 CER 2.43% vs 固定 30 s 12.63% / 60 s 15.81% |
| E2 聚类方式 | ✅ **已出数**（见 5.1） |
| E3 增强门控 | ✅ **已出数**（见 5.3）：none / gated 均为 2.43%，full 4.49% |
| E4 噪声鲁棒性 | ✅ **已出数**（见 5.4）：0/5/10/15 dB 四档 + 门控对照 |
| E5 识别模型 | ✅ **已出数**（见 5.5）：Paraformer 2.43% vs SenseVoice 12.52%（同分块） |
| E6 端到端效率 | ✅ **已出数**：L5 40.5 min，RTF 0.078（含句级重聚与切句）、显存峰值 3384 MB（R5 ≤1/3、R6 ≤8 GB 均达标） |
| 真实模型联调 | ✅ 全部真实后端（FSMN-VAD / CAM++ / Paraformer / CT-Punc） |
| 人工标注子集 | ✅ L5《二泉映月》190 段（`annot/L5_erquan/`）；L6 已逐行精校 314 行（`annot/L6_congcong_标注_简表.txt`） |

> 全部数值来自 L5 全课（40.5 min）+ 真实后端 + 人工精校 190 段真源。
> 参与对比的运行：`outputs/L5_reseg`（当前默认配置）、`outputs/exp_E1_fix30`、
> `outputs/exp_E1_fix60`、`outputs/exp_E3_none`、`outputs/exp_E3_full`、
> `outputs/exp_E2_nohier`。原始 JSON 在 `reports/eval_*.json`。

### 5.1 E2：分层聚类（改进点 B）

同一节课、同一后端，仅改 `speaker.clustering.hierarchical`，真源 `annot/L5_erquan/ref_aligned.json`：

| 配置 | 分段级角色正确率 | CONF | CER | 句数 | 话轮 | RTF |
|---|---|---|---|---|---|---|
| 分层（默认） | 86.8% | 7.82% | **2.43%** | 188 | 65 | 0.036 |
| 全局（关） | **87.4%** | **7.69%** | 3.10% | 187 | 65 | 0.039 |

结论：分层聚类的收益在**识别侧**（聚类标签决定分块边界，进而决定切句与 CER），
不在角色侧。写报告时 E2 必须同时给 CER 与角色两列；只看 DER 会得出"改进点 B 无用"
的错误结论。原始记录：`reports/eval_E2_nohier.json`、`reports/eval_L5_recl_on2.json`。

### 5.2 E1：分块策略（改进点 A）

同一节课、同一后端，仅改 `chunking.strategy`：

| 配置 | CER | CONF | 分段级角色正确率 | MISS / FA | 句数 | RTF |
|---|---|---|---|---|---|---|
| **自适应（默认）** | **2.43%** | 5.91% | **90.0%** | 7.6% / 0.8% | 205 | 0.078 |
| 固定 30 s | 12.63% | 4.32% | 88.9% | 18.1% / 9.8% | 232 | 0.079 |
| 固定 60 s | 15.81% | **2.98%** | 90.0% | 10.9% / 17.4% | 203 | 0.083 |

这是本轮最值得写进报告的一张表，因为它**同时说明了两件事**：

1. 固定分块把 CER 从 2.4% 打到 12.6%/15.8%（5~6 倍）。原因是硬切落在词中间，
   接缝去重再强也救不回来，而且切点与 VAD 区间不一致，MISS/FA 同时恶化。
2. **但固定 60 s 的帧级角色混淆（CONF 2.98%）是三者最低的**。因为一个 60 s 块里
   通常只有一个人说话，帧级日志几乎不出错——**只看 DER 会选错方案**。

所以"改进点 A（自适应分块）"的收益在识别侧与语音检测侧，角色正确率只是打平。
原始记录：`reports/eval_exp_E1_fix30.json`、`reports/eval_exp_E1_fix60.json`。

### 5.3 E3：增强门控（改进点 C）

同一节课、同一后端，仅改 `enhance.mode`：

| 配置 | CER | CONF | 分段级角色正确率 | 跨角色句 | RTF |
|---|---|---|---|---|---|
| 不增强（none） | **2.43%** | 5.87% | 90.0% | 17/210 (8.1%) | 0.076 |
| **门控（gated，默认）** | **2.43%** | 5.91% | 90.0% | 27/205 (13.2%) | 0.078 |
| 全程增强（full） | 4.49% | 6.19% | 88.4% | 20/211 (9.5%) | 0.086 |

三点结论：

1. **全程增强明显伤识别**（CER 2.43% → 4.49%）：谱减法的"音乐噪声"对 Paraformer
   是实打实的干扰。这条支持"只在低 SNR 才增强"的设计，不支持"一律增强"。
2. **门控与不增强在 CER 上完全一致**（都是 2.43%）：L5 这份录音底噪低，SNR 门限
   （12 dB）几乎没触发。要说清门控的价值，必须在低 SNR 素材上看——那是 E4 的任务，
   所以 E3 的结论不能只写"门控没用"。
3. 跨角色句数在三次运行间有 8.1%~13.2% 的波动（17 / 27 / 20 句），而 CER 不变。
   说明**切句结果对音频的极小扰动敏感**（增强会改变声纹嵌入），
   这一项不宜作为"谁更好"的判据，只作诊断。

原始记录：`reports/eval_exp_E3_none.json`、`reports/eval_exp_E3_full.json`。

### 5.4 E4：噪声鲁棒性

在 L5 上叠合成底噪（120 Hz 空调嗡声 + 宽带噪声 + 50 Hz 工频，
`scripts/make_noisy_variants.py`），真源时间轴不变：

| SNR | CER | 分段级角色正确率 | CONF | MISS | 句数 | RTF |
|---|---|---|---|---|---|---|
| 无噪 | **2.43%** | **90.0%** | 5.91% | 7.6% | 205 | 0.078 |
| 15 dB | 7.34% | 86.8% | 7.07% | 24.1% | 216 | 0.076 |
| 10 dB | 11.19% | 87.9% | 7.04% | 30.4% | 213 | 0.085 |
| 5 dB | 17.44% | 87.9% | 5.09% | 32.7% | 197 | 0.078 |
| 0 dB | 35.14% | 81.6% | **2.12%** | **43.0%** | 168 | 0.073 |

**门控在低 SNR 下到底有没有用**（同 SNR、只切 `enhance.mode`）：

| SNR | gated | none | 差 |
|---|---|---|---|
| 5 dB | **17.44%** | 17.92% | −0.48 pp |
| 10 dB | 11.19% | **11.13%** | +0.06 pp（持平） |

四条结论：

1. **CER 随 SNR 单调恶化**（2.43 → 35.14%），10 dB 就翻 4.6 倍，说明 Paraformer 对
   宽带噪声敏感；15 dB 才勉强可用（7.34%）。
2. **角色正确率比识别稳健得多**：5~15 dB 都在 86.8~87.9%，只有 0 dB 掉到 81.6%。
   声纹嵌入对加性噪声比 ASR 耐受，这是报告里值得强调的一点。
3. ⚠️ **0 dB 那行 CONF 2.12% 是假象**：MISS 高达 43%，系统只处理了不到六成语音，
   剩下的都是高置信片段。**低 SNR 场景必须同时报 MISS，否则会被"CONF 更好"骗**。
   这和 5.2 里"固定 60 s 的 CONF 最低但 CER 最差"是同一类陷阱。
4. 门控收益微弱（5 dB 上 −0.48 pp，10 dB 持平）：合成噪声是稳态宽带噪声，
   谱减法对它的抑制有限；真实教室里的**非稳态人声噪声**才更考验门控，
   这条要作为局限写进报告，不能拿合成噪声的结论当作门控无效。

原始记录：`reports/eval_exp_E4_snr*.json`、`reports/exp_E4.md`。

### 5.5 E5：识别模型（Paraformer vs SenseVoice）

SenseVoiceSmall 走 FunASR 同一个 `AutoModel` 接口（`src/asr/backends.py::SenseVoiceASR`），
权重 `iic/SenseVoiceSmall` 从 ModelScope 拉，未引入新依赖：

| 分块策略 | Paraformer-large | SenseVoice-small | 差 |
|---|---|---|---|
| 自适应（默认） | **2.43%** | 12.52% | +10.09 pp |
| 固定 30 s | **12.63%** | 22.03% | +9.40 pp |

Paraformer 在中文字错率上明显更好，两种分块下差距都在 9~10 pp。

**这个对比有三处对 SenseVoice 不利，必须一起写进报告**，否则结论会失真：

1. **它不输出词级时间戳**。Paraformer 的 `pred_timestamp + CT-Punc` 能在 280 s 的
   大块内部逐句定位（L5 开头 9–285 s 是音乐，VAD 当成语音给了整块），SenseVoice
   只能整块一条片段，时间与句子粒度都退化（53 句 vs 205 句）。对齐命中率也从 98%
   掉到 87%，所以它的分段级角色正确率（68.4%）不能与 Paraformer 的 90.0% 并列。
2. **没有热词**：Paraformer 侧可以配 `asr.hotword`，SenseVoice 这条路没接。
3. **模型规模不同**：SenseVoiceSmall ≈ 230 M，Paraformer-large 同样量级但中文专精；
   要公平还得补一个中文专精的 Large 版本。

结论只用于回答"为什么选 Paraformer 而不是 SenseVoice"：**中文 CER 差 5 倍，且缺词级
时间戳会连带打断断句与说话人链路**。E5 到此为止，不再扩模型清单。

原始记录：`reports/eval_exp_E5_sensevoice.json`、`reports/eval_exp_E5_sense_fix30.json`。

> ⚠️ **mock 数值不得写入报告。** 合成数据上的 DER/cpCER 只反映代码路径是否正确，
> 不反映真实场景性能。E1–E6 的正式数值必须在真实课堂录音 + 真实 ASR 后端上重跑。

## 5.6 L6《匆匆》跨课验证（融合真源）

L5 之外没有第二份人工真源，于是用三路信息拼了一份：人工核对的 52 组（第 1–93 行）原样保留，
其余 227 句由系统文本 + 手机转写 + 话轮结构判定，课末 14 段课外旁白排除。判读依据与低置信清单见
`configs/L6_role_model.json`。

| 指标 | L6 | L5 | 说明 |
|---|---|---|---|
| CONF（帧级） | **5.10%** | 5.91% | 可比 |
| DER（collar .25） | 5.92% | 14.24% | 真源边界取自同一运行，不可跨课直比 |
| 分段级角色正确率（全 302 段） | 86.4% | 90.0% | 含人工拆分组，系统一句只能对一半 |
| 分段级（剔除拆分组 255 段） | **92.5%** | — | 同口径 |
| 提问 P / R | 60.7% / 100% | 57.1% / — | 真源含指令，口径未统一 |
| RTF | 0.071 | 0.078 | 持平 |

校验：模型判读与手机标签在 ≥3 s 的 125 句上一致 89.6%（手机高确定子集 95.9%）；
系统在人工区与模型区的角色正确率 92.9% vs 92.5%，说明融合没有系统性偏袒。

错误结构：剔除拆分组后 19 处判错，16 处是教师句被判成学生（12 处 ≤3 s），3 处是学生句被判成教师，
**再次指向 1–3 s 短句**，与 L5 一致。

原始记录：`reports/L6_congcong.md`、`reports/eval_L6_congcong.json`、`annot/L6_congcong/ref.json`。

## 5.7 L6 四版本优化对照（精校真源，2026-11-22）

这一节是"跨版本怎么比"的样板，也是本项目口径结论的来源。

**真源。** `annot/L6_congcong_标注_简表.txt`，314 行，一行一句，`1`/`2` 前缀表示教师/学生，
不含时间戳。它由作者按录音逐句校订，**不由任何一次运行的输出预填**——早期 302 段真源正是
由旧运行转写预填的，残留错误与旧版本同向，导致 CER 排序反转（详见 ARCHITECTURE 4 节与
`reports/L6_评审_精校真源.md`）。

**运行。** 同一音频、同一后端（CAM++ / fsmn-vad / Paraformer-large / CT-Punc），四个代码版本：

| 版本 | 代码 | 累计改动 |
|---|---|---|
| V0 | `57c21c4`（独立 worktree `work/base57`） | — |
| V1 | `bd92566` | 句级重聚门控、混合话轮多次切换、保留真实停顿、空档补识别 |
| V2 | 当前工作区默认配置 | 加不确定归属标记、短话轮复核 |
| V3 | `configs/L6_boundary_review.yaml` | 再加接缝局部重识别 |

**打分。** 三个脚本，都是文本口径，不看时间：

```bash
python scripts/eval_plain_ref.py --run outputs/l6_cur_default --json-out reports/eval_plain_l6_cur_default.json
python scripts/eval_cpcer.py     --run outputs/l6_cur_default --json-out reports/cpcer_l6_cur_default.json
python scripts/make_audit_table.py     # 逐行四色评审表 reports/L6_评审_逐行.html
python scripts/summarize_plain_eval.py > reports/eval_plain_summary.json
```

**结果**（`reports/plain_bench.json`、`reports/cpcer_l6_*.json`）：

| 指标 | V0 | V1 | V2 | V3 |
|---|---|---|---|---|
| 分角色拼接字面准确率 | 77.4% | 82.0% | 82.3% | **82.5%** |
| 非并句行角色正确率 | 92.9% | 95.4% | **95.6%** | 95.6% |
| 独立判错（行） | 13 | 7 | 7 | **7** |
| 端到端行级正确率 | **86.4%** | 83.6% | 84.7% | 84.6% |
| 跨角色并句（句） | **18** | 36 | 33 | 33 |
| 整篇 CER | 7.25% | 4.15% | **4.10%** | 4.17% |

**结论。** 判定能力（前两行）上升，切分粒度（后两行）下降，错误总量 79→76 行基本持平。
所以报告里成组报数、分开归因，不把"端到端行级"当唯一结论。

**注意。** V0 必须用 `git worktree` 取出 `57c21c4` 全树，不能只在 HEAD 上回滚几个文件——
`bd92566` 已经包含第 1–4 项，回滚不彻底会得到"基线一样好"的假象。另外不要显式传
`--config configs/base.yaml`，否则后端会静默退回 MFCC（ARCHITECTURE 5.11）。

## 5.8 L6 端到端分人轨道（P1，精校真源，2026-11-22）

动机：5.7 的四版本再往上抠，瓶颈已经不在识别（CER 4.1%），而在**段内混人**——
33 句跨角色并句波及 83 行。换 ASR 补不回这一块，换架构才可能。

**做法。** `src/mtd/`：MOSS-Transcribe-Diarize 0.9 B 一次解码同时出时间 / 说话人 / 文本，
5 min 窗 + 30 s 重叠；每窗局部标签（`S01…S15`）用 CAM++ 二聚类归并成 2 人。
文本有三种来源，`mtd.text_backend` 切换：

| 值 | 做法 |
|---|---|
| `mtd` | 模型自出的文本（单遍，无前置依赖） |
| `align`（默认） | 主链 Paraformer 的**字级时间戳**按时间落进 MTD 段（两遍法） |
| `paraformer` 等 | 按段重调 ASR（已证伪，CER 14.4%） |

```bash
# 整课（约 13 min，显存 4.7 GB）
python scripts/run_mtd.py --audio data/lecture/L6_congcong.mp3 --out outputs/l6_mtd \
    --hotwords "朱自清, 匆匆, 一去不复返, 杨柳枯了"
# 只调归并参数（复用已解析的段，26 s）
python scripts/run_mtd.py --audio data/lecture/L6_congcong.mp3 --out outputs/l6_mtd \
    --reuse outputs/l6_mtd --set mtd.text_backend=mtd
```

**结果**（`reports/mtd_p1_评审.md`、`reports/mtd_p1_summary.json`）：

| 口径 | 主链 V2 | MTD + `align` | MTD 自文本 |
|---|---|---|---|
| 覆盖 | 89.5% | 87.9% | **94.3%** |
| 行级角色正确率 | 84.7% | **85.9%** | 82.1% |
| 非并句行独立判错 | 7 | 7 | **6** |
| 并句致错 | 36 | **32** | 47 |
| 老师角色 | 85.3% | **91.0%** | 90.8% |
| 学生角色 | **83.7%** | 76.8% | 67.9% |
| 漏句（行） | **33** | 38 | **18** |
| 整篇 CER | **4.10%** | 4.64% | 12.72% |
| cpCER | **82.3%** | 79.0% | 71.9% |

**怎么读。** 切分与老师一侧全面变好（并句 −4、老师 +5.7），漏句也更少；但学生一侧掉 6.9 点，
原因是"教师问句 + 学生短答"之间没有停顿时 MTD 仍吐成一段，标签按多数归给老师。
cpCER 对归属错双倍计罚，所以这一处把行级的收益全抵掉了。

**三条坑（都写进代码注释了）。**

1. **归并必须显式指定声纹后端**：`base.yaml` 里 `speaker.backend: mfcc` 是旧键，
   `backends.speaker.name: campplus` 在"配置文件自己写了旧键"时不会覆盖它（registry 的
   `allowed` 规则）。用 38 维 MFCC 去聚类，角色准确率 96.7% → 57%，簇心余弦 0.96（等于没分开）。
   现在由 `mtd.embed_backend` 显式指定。
2. **`align` 的字级时间戳取 `transcript.json`，不要取 `asr_segments.json`**：后者留着
   空档复跑的重复字，拼起来会把 180 字文本复制两遍，CER 虚高到 10%。
3. **600 s 窗口会复读**：整课 20 min 吐不完一窗。已改 5 min，并加"撞 max_new_tokens 或尾部
   20-gram 重复 ≥4 次就对半重跑"的兜底。

## 6. 合成数据上的流程验证记录（仅供工程参考）

以下是 W1 用 4 分钟合成课堂录音（3 人、SNR 16 dB）验证流程时得到的结果，
**不是实验结果**，仅用于确认代码路径：

| 项 | 结果 | 说明 |
|---|---|---|
| VAD 边界 F1 | 1.00（±200 ms），误差 ~70 ms | 合成语音间隙干净，仅为上限参考 |
| 说话人数量 | 2（真值 2） | 合成脚本中第三个说话人未被安排到台词 |
| DER | 3.98%（MISS 0 / FA 2.26 / CONF 1.72） | 误差主要来自 VAD 补白越界 |
| 分块 | 9 块，均值 25.6 s，边界落在语音内 0/16 | 改进点 A 的预期行为 |
| 固定 30 s 基线 | 边界落在语音内 12/12，cpCER 11.90% | 与自适应 10.94% 的差异来自模拟截断 |
| RTF | 0.005 | mock 后端，不代表真实 ASR 开销 |
