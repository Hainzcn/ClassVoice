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
| 边界 F1 | 边界点 ±200 ms 一对一匹配的 F1 | 越高越好 |
| boundary_inside_ratio | 块边界落在语音内部的占比（不依赖 ASR 的分块质量证据） | 越低越好 |
| RTF | 墙钟时间 / 音频时长 | 越低越好（R5 要求 ≤ 1/3） |
| enhance_ratio | 触发增强的块占比 | 仅描述性 |
| rollback_ratio | 触发增强后被回退的比例 | 仅描述性 |

## 5. 当前状态（2026-11-18，W1）

| 项 | 状态 |
|---|---|
| E1 / E2 / E3 / E4 脚本 | ✅ 已在合成数据上验证流程可跑通 |
| E1–E6 数值 | ⏳ **尚无有效数值**：合成数据上的运行均为 `asr.backend=mock`；真实后端的样例只有 18 s，不足以支撑实验 |
| 真实模型联调 | ✅ 已完成（CPU）：Paraformer-large / FSMN-VAD / CAM++ 均在真实语音上验证 |
| 人工标注子集 | ⏳ 待启动（W3 里程碑） |

> ⚠️ **mock 数值不得写入报告。** 合成数据上的 DER/cpCER 只反映代码路径是否正确，
> 不反映真实场景性能。E1–E6 的正式数值必须在真实课堂录音 + 真实 ASR 后端上重跑。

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
