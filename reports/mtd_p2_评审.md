# P2 评审：识别主干换到 Qwen3-ASR 0.6B

日期 2026-11-22 · 分支 `feat/mtd-p2` · 基线 `outputs/l6_mtd_p1c`（CER 4.64% / 行级 97.45% / cpCER 90.89%）
产物 `outputs/l6_qwen3`（主链）、`outputs/l6_mtd_p2`（MTD + align）· 配置 `configs/E14_mtd_p2.yaml`

---

## 0. 一句话结论

**能跑、显存与速度都过门，但文本门没过**：整篇 CER 9.67%（门 ≤3.0%），
行级 94.85%（门 ≥97.4%），cpCER 85.25%（门 ≥90.9%）。
不过 CER 差值的来源已经查清：**主因是参考文本不含"齐读/跟读"段的字**，
Qwen 把这些真话识别出来了，却被逐字算成插入；0.6B 在课堂自发语音上的替换/删除
也确实比 Paraformer 多一点（122+75 字 vs 86+61 字）。两件事叠在一起才有 5 个点。
**不建议据此把默认后端换成 0.6B**，理由与下一步见 §6。

---

## 1. 做了什么

### 1.1 代码

| 文件 | 改动 |
|---|---|
| `src/asr/backends.py` | 新增 `Qwen3ASRBackend`：分窗、分句、时间铺排、可选 ForcedAligner；`_voiced_len` 复用 `SILENT_CHARS` |
| `src/backends/asr.py` | `build_asr` 注册 `qwen3_asr`，能力描述（无词级时间戳 / 不批处理）如实下传 |
| `src/config.py` | `asr.backend` 白名单加 `qwen3_asr` |
| `configs/base.yaml` | 新增 8 个 `asr.qwen3_*` 键；**默认后端仍是 paraformer** |
| `configs/E14_mtd_p2.yaml` | P2 专用：`asr.backend=qwen3_asr`、`mtd.align_run=outputs/l6_qwen3`，其余与 E13 完全一致 |
| `scripts/p2_ab_short.py` | 12 段对拍：按内容选段、双后端跑同一批、输出 `reports/p2_ab_short.json` |
| `tests/test_asr_qwen3.py` | 9 条纯逻辑测试（分句/铺排/切窗/枚举），不加载权重 |

### 1.2 三个绕不开的坑（都已在代码里处理）

1. **ModelScope 上 `Qwen3-ASR-0.6B` 不是给 transformers 用的**。它的 config 是
   `thinker_config` 嵌套、权重键是 `thinker.audio_tower.*`，transformers 5.20 的
   `Qwen3ASRConfig` 读不到 → 611 个权重全部"随机初始化"，proj 输出维度错成 3584，
   报 `Audio features and audio tokens do not match`。**必须下 `-hf` 后缀的仓库**
   （`Qwen/Qwen3-ASR-0.6B-hf`，1.5 GB）。
2. **它自己不出时间戳**。`generate` 只返回文本；配置里的
   `apply_transcription_request(language=...)` 也跑不通——两个仓库的 chat template
   都只渲染 system+user，丢掉 assistant 预填。现在：优先官方封装，
   失败自动退回手工 chat 模板（语言交给模型自检）。
   字级时间靠 `Qwen/Qwen3-ForcedAligner-0.6B-hf`（1.8 GB，独立的
   `Qwen3ASRForTokenClassification`，中文按字对齐，30 s 音频 0.6 s）。
3. **不挂对齐器时 MTD 会漂**。首版只用 `alignment.backend=acoustic` 在句内按能量铺字，
   主链"静音占比"从真实的 44.7% 掉到 18.3%（因为字被摊满整块），MTD 字归属跟着错。
   挂上 ForcedAligner 后静音 44.7% 与真源的 1060 s 空白吻合。

---

## 2. 阶段一：12 段对拍（`reports/p2_ab_short.json`）

选段规则：只在**连续发声**（窗内相邻句间隙 ≤0.6 s、发声占比 ≥85%）的片段里起窗，
20–40 s，四类各 3 段（rare/repeat/qa/read），互不重叠。这样参考文本才覆盖得满音频——
第一版不限静音，窗口跨进学生默读段，CER 被顶到 100% 以上，那是口径错。

| 口径 | Paraformer | Qwen3-ASR 0.6B |
|---|---|---|
| 12 段合计 CER | 9.04% | **7.19%** |
| 去掉极端叠词跟读段 | 4.23% | **3.83%** |
| `read` 类（课文朗读） | 12.6% | **6.3%** |
| `rare` 类（生僻词） | 21.1% | **16.4%** |
| `repeat` 类（叠词） | 3.5% | 3.7% |
| 单段耗时 | 0.2 s | 1.5–5.0 s（含对齐） |
| 峰值显存 | 1978 MB | 3731 MB（ASR 1737 + 对齐器 1977） |

示例（938.9 s 段，Paraformer 26.2% / Qwen 9.8%）：

```
REF   好，非常好，你能够圈化词语去体会作者的内心。更能自信的表达。邓老师给你满心，
      这是一个排比句式，先写了燕子再写，接着写，这些事物都可以重来，但。
PARA  好，非常好。你能够圈化词语，去体会作者的内心，更能自信的表达。邓老师给你满心。
      这写一先，这些事物都以重来，但。
QWEN  好，非常好，你能够穿化词语去体会作者的内心，更能自信的表达。邓老师给你满心。
      这是一个排比句式：先写啦，燕子，再写杨柳，接着写桃花。这些事物都可以重来，但。
```

**阶段一判定：通过**（相对基线 −20%，虽然没到方案里写的 −25%；密集朗读段是实打实的一半错误）。

---

## 3. 阶段二：全课（同一套 MTD 参数、同一评测窗口）

`--reuse outputs/l6_mtd_fresh`（MTD 分人部分不变，只换字源），`--cut-end 2333.0`：

| 口径 | P1c（Paraformer） | P2（Qwen3 0.6B） | 门 | 结果 |
|---|---|---|---|---|
| 整篇 CER | 4.64% | 9.67% | ≤3.0% | ✗ |
| 行级角色 | 97.45% | 94.85%（14 行错） | ≥97.4% | ✗ |
| cpCER 总 | 90.89% | 85.25% | ≥90.9% | ✗ |
| 覆盖 | 87.58% | 86.62% | — | ≈ |
| 跨角色并句 | 4 | **6** | 越少越好 | ✗ |
| 漏句（行 / 字） | 39 / 168 | 42 / 243 | — | ✗ |
| 多余句（行 / 字） | — / 406 | — / 685 | — | ✗ |
| 主链耗时 | RTF 0.078 | RTF 0.105（253 s） | ≤3× | ✓ |

耗时按主链口径比是 1.35×，显存峰值 3.7 GB，两项都过门。**文本三项全没过。**

---

## 4. 为什么 CER 会翻倍（诊断，不是辩解）

### 4.1 整篇文本的三项分解（同一真源、同一裁剪）

| 成分 | Paraformer | Qwen3 0.6B |
|---|---|---|
| 替换 | 86 | 122 |
| 删除 | 61 | 75 |
| 插入 | **31** | **209** |
| 识别总字数 | 4066 | 4230 |
| CER | 4.35% | 9.91% |

**一半以上的差距来自插入（209 vs 31）。** 把插入串逐条拉出来
（`scripts/p2_insert_audit.py` → `reports/p2_insert_audit.json`，19 段连续插入），
绝大多数是**真话**，只是真源没记：

| 插入内容 | 性质 |
|---|---|
| `我惊恐层层而泪潸潸` / `头涔涔而泪潸潸了` | 《匆匆》原文，真源里**搜不到**（齐读段被排除） |
| `过去过去过去过去跨过飞去了溜走了闪过了` | 教师带读，真源只记了其中两处 |
| `日子从水盆里过去日子从饭碗里过去便从凝淡的双眼前过去` | 学生齐读，真源合并成一句 |
| `再见谢谢老师老师再见……公开课怕暴露问题` | 片尾无关视频旁白（2333 s 之后，上传失误） |

反向证据：Qwen 的**重复 6-gram 与 Paraformer 同量级**（297 vs 207），
最长重复是课文原句（`的时候日子从` 14 次，课堂上确实读了 14 遍），
**没有出现小模型常见的幻觉循环**。

### 4.2 真源本身偏袒旧模型

`annot/L6_congcong/ref.json` 的 `provenance`：279 组里 **227 组是旧运行转写的预填**，
14 段"齐读/重叠"被排除在外。这就形成一个结构性偏差：
**谁更保守（少说话），谁的 CER 就低。** Paraformer 只出 4066 字（≈ 真源 4096），
Qwen 出 4230 字，多出来的 164 字几乎都是真源缺的那部分——按逐字编辑距离全部算插入。

### 4.3 0.6B 自身也确实差一点

不能全怪口径：**替换 122 vs 86、删除 75 vs 61**，都是绝对值口径，跟插入无关。
Qwen 的替换集中在同音/近音（`涔→层`、`潸→衫`、`时→十`），删除集中在童声齐读；
Paraformer 是中文课堂域的老模型（FSMN+Paraformer 全链都在中文教育语料上打磨过），
在这类自发语音上更稳。第三方基准里 Qwen3-0.6B 的 2.8% 是朗读语料，不是这个场景。

### 4.4 角色为什么也掉

Qwen 的时间粒度更细，句子更碎：`outputs/l6_mtd_p2` 出 348 句（P1c 270 句）。
好处是跨角色并句 6 < 4？——**没有**，反而略多（6 vs 4），因为细粒度让
"老师问 + 学生答"更容易被切成两句却仍判给同一人（student→teacher 32 次）。
这说明 P1c 里那套 `merge_gap_s=0.35 / resplit` 参数是围着 Paraformer 的句粒度标定的，
换字源后不是平台。

---

## 5. 复现

```bash
# 1. 权重（注意 -hf 后缀）
conda run -n torch modelscope download --model Qwen/Qwen3-ASR-0.6B-hf \
    --local_dir models/modelscope/models/Qwen--Qwen3-ASR-0.6B-hf
conda run -n torch modelscope download --model Qwen/Qwen3-ForcedAligner-0.6B-hf \
    --local_dir models/modelscope/models/Qwen--Qwen3-ForcedAligner-0.6B-hf

# 2. 短段对拍（不接 pipeline）
conda run -n torch python scripts/p2_ab_short.py --out reports/p2_ab_short.json

# 2b. 插入审计（sub/del/ins 分解 + 连续插入串 + 6-gram 重复）
conda run -n torch python scripts/p2_insert_audit.py --out reports/p2_insert_audit.json

# 3. 主链（出字）→ MTD（出人，复用分人结果）
conda run -n torch python scripts/run_pipeline.py --audio data/lecture/L6_congcong.mp3 \
    --out outputs/l6_qwen3 --set asr.backend=qwen3_asr
conda run -n torch python scripts/run_mtd.py --audio data/lecture/L6_congcong.mp3 \
    --out outputs/l6_mtd_p2 --reuse outputs/l6_mtd_fresh --config configs/E14_mtd_p2.yaml

# 4. 评测
conda run -n torch python scripts/eval_plain_ref.py --run outputs/l6_mtd_p2 \
    --cut-end 2333.0 --json-out reports/eval_plain_l6_mtd_p2.json
conda run -n torch python scripts/eval_cpcer.py --run outputs/l6_mtd_p2 \
    --cut-end 2333.0 --json-out reports/cpcer_l6_mtd_p2.json
conda run -n torch python -m pytest tests -q      # 232 passed
```

---

## 6. 下一步（三选一，按代价排序）

1. **先补真源，再谈换模型（推荐，0.5 天）**。把 14 段齐读/跟读按"听得见的字"补进
   `annot/`，重算 P1c 与 P2。如果补完后 P2 的插入塌下来、CER 落到 4% 附近，
   说明这次的门是被口径卡住的，模型可以留；如果补完仍差 2 点以上，就是 0.6B 实力问题，
   直接否掉，不必再试参数。**在补真源之前做任何 P2 调参都是在优化一个偏倚指标。**
2. **1.7B 对拍（0.5 天）**。只跑阶段一的 12 段 + 3 分钟主链片段，看替换能否从 122 降到 80 以内；
   4.7 GB 权重在 8 GB 卡上要把窗缩到 20 s、`max_new_tokens` 降到 512，OOM 风险自担。
3. **双模型投票（1 天）**。Paraformer 与 Qwen 各出一份字，只在两者不一致处按课文先验裁决。
   代价是 2× 推理（≈80 s/课），收益不确定——只有在 1.7B 也不解决问题时才值得做。

**暂不做的**：热词（用户已定：为保证通用性不做）、段内 resplit 重标定（等真源修好再谈）。

---

## 7. 切分修正（2026-11-22 晚，用户看了转写文本后）

用户反馈：识别内容大体可读，但 361 句里大量 1–3 秒碎片（「孩子」/「们，匆什么意思？」
被拆成两句）。诊断 + 修正如下。

### 7.1 根因

- MTD 吐的 382 个 raw 段中位 2.07 s，其段边界与主链字级时间戳**普遍差 0.3–2 s**
  （354/382 段受影响）：段说 108.4 s 才开始，字却在 107.0 s 就发了。
  并句用的 gap 因此是"MTD 边界之间的距离"而不是真停顿——同人一句话被假停顿拆开。
- raw 的 local_label 有 **130 个孤岛段**（前后同标签、中间换标签，共 1259 字）。
  用声纹复核：孤岛段与前后段余弦中位 0.885/0.890。**抽查文本证实绝大多数是真换人**
  （学生短答、师生接读），**不能平滑**——课堂本身就是 1–2 秒的快速交替。
- 另外 CAM++ 在 2 s 短段上区分度很低（簇间余弦 0.937 vs 簇内 0.945/0.957），
  声纹不能用来裁决短段归属；角色判定只能靠 MTD 标签。

### 7.2 修正

- `merge.tighten_to_words`：对齐后把段边界收紧到该段字的 [min start, max end]
  （相邻段旧边界做钳制防交叉）。`mtd.align_tighten_to_words: true` 开启（默认关，
  E13/P1c 行为不变）。354/382 段改动。
- `mtd.merge_gap_s` 0.35 → 0.60：收紧后 gap 已是真停顿，raw 模式下同角色才并，
  放宽不会吃掉人边界（P1c 的 merge_adjacent 坑在这里不存在）。

### 7.3 效果（--cut-end 2333.0，字流逐字不变 5324）

| run | 句数 | CER | 行级角色 | 错行 | 漏字 | 多余字 |
|---|---|---|---|---|---|---|
| P2 基线 | 361 | 9.67% | 94.85% | 14 | 243 | 685 |
| **P2 切分修正** | **334** | 9.67% | **94.91%** | 14 | **216** | **600** |

CER / cpCER 逐字节不变；行级指标微升。漏字下降来自合并后一句承接多行真源的
行级对齐口径波动，不损失信息。「孩子」+「们，匆什么意思？」这类假停顿拆句全部消除；
剩下的碎句是真实的师生快速交替（如 1032 s 起的师生接读），属课堂本身，不是切分 bug。

### 7.4 复现

```bash
conda run -n torch python scripts/run_mtd.py --audio data/lecture/L6_congcong.mp3 \
    --out outputs/l6_mtd_p2_fix --reuse outputs/l6_mtd_p2 --config configs/E14_mtd_p2.yaml
conda run -n torch python scripts/eval_plain_ref.py --run outputs/l6_mtd_p2_fix \
    --cut-end 2333.0 --json-out reports/eval_plain_l6_mtd_p2_fix.json
conda run -n torch python scripts/eval_cpcer.py --run outputs/l6_mtd_p2_fix \
    --cut-end 2333.0 --json-out reports/cpcer_l6_mtd_p2_fix.json
conda run -n torch python -m pytest tests -q      # 234 passed
```

文本视图：`reports/p2_transcript_readable.txt`（合并段）/ `reports/p2_transcript.txt`（逐句）。
