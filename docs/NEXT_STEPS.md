# 下一步工作方向（交接用）

> 写给下一个会话，也写给几天后的自己。当前 HEAD `252eab7`，`pytest -q` 56 条全绿，
> 工作树干净。所有产物都在 `A:\programs\works\7`，旧工作树 `Worktrees\7\master-b2093649` 为空目录。

## 0. 三分钟上手

```bash
conda activate torch                       # Python 3.10.20 / torch 2.6.0+cu124
export MODELSCOPE_CACHE=models/modelscope  # 权重在项目内 models/modelscope

# 跑一节课——后端必须显式指定，漏了就退回 mock，数字全是假的
python scripts/run_pipeline.py --audio data/lecture/L5_erquan.mp3 \
  --out outputs/L5_try \
  --set vad.backend=fsmn --set speaker.backend=campplus --set asr.backend=paraformer

# 打分（三步，缺一不可）
python scripts/align_ref.py  --run outputs/L5_try/L5_erquan --ref annot/L5_erquan/ref.json
python scripts/eval_vs_ref.py --run outputs/L5_try/L5_erquan \
  --ref annot/L5_erquan/ref_aligned.json --out reports/eval_L5_try.json
python scripts/compare_runs.py reports/eval_L5_*.json --out reports/opt_compare.md
```

真源在 `annot/L5_erquan/`（教师从 197 行标注表逐句精校，`scripts/annot_to_ref.py` 生成）。
**`ref_aligned*.json` 是"真源对齐到某一次运行的逐字时间戳"的产物，不能跨运行复用**，
换一次运行必须重跑 `align_ref.py`。

## 1. 现在到哪一步

| 项 | 数值 | 口径 |
|---|---|---|
| 端到端链路 | M1–M6 全部打通，L1–L6 六份实录跑通 | 112 min 素材、RTF 0.067 |
| 句数 / 真源段数 | 205 / 190 | 切句后比人工多 15 句，均值 7.0 s |
| CER | 2.43% | 整篇字错率（切分不改文本拼接） |
| 分段级角色正确率 | **90.0%** ✅ | 逐段比对 teacher/student（重聚 + 切句后） |
| 帧级角色错误率 CONF | **5.91%** | 同一套参考时刻 |
| 跨角色句 | 27/205（13.2%） | 一句里含两个人（原 28/188） |
| 话轮切换 | **83 / 88** | 接近真源 |
| 提问 P / R | 57.1% / 72.7% | 总 31 次，有效 17，设问 11 |
| RTF / 显存 | 0.078 / 3384 MB | 40 min 单节（滑窗嵌入让 RTF 翻倍，仍远低于 1/3 上限） |

**一句话**：技术主线（角色归属）已达标 90%。剩下的缺口在**实验数值**与**交付物**，
不在算法。声纹这条线也基本到顶：教师模板法（`src/speaker/teacher.py`）已实现并证伪，
模板精度很高（与神谕模板余弦 0.997），但系统标签与模板判定的分歧只有 16 句，
且多数是"学生朗读课文"（声纹上真的像老师），再调只是换个错法。

## 2. 缺口（按交付风险排序）

1. ✅ **E1–E6 六组全部出数**（`docs/EXPERIMENTS.md` 5.1–5.5），考核硬项已满足。
   其中三组都出现了"单看 DER 会选错方案"的陷阱，报告里要把这层写出来。
2. **真源只有一节 L5**：所有调参都在这 40 min 上做，泛化性无从证明；
   L6（系统判 4 簇，实为 1 师 + 至少 2 生 + 课末旁白）已跑通但没有人工标注（切句切了 55 句，
   抽查文本看着合理，但没有真源无法量化）。这是**下一个最该做的事**。
3. **报告初稿已写**（`docs/REPORT.md`，6048 字中文，1-4 章 + 第 8 章 + 附录，
   含三张图 `reports/figs/*.png`）。**待人工补**：封面组员信息、8.3 个人收获、
   分工说明、AI 工具使用声明（模板在 `docs/course/考核报告模板.md`），
   之后用 `tools/mdreport` 转 DOCX。
   **演示视频未开始**（3–5 min，需录屏）。
4. **工程清理**：`outputs/` 里堆了近二十套运行，交付前只留三套。

---

## 3. 方向 A：角色归属（**已完成，90.0%**）

目标原是 83.7% → ≥90%、话轮 71 → ≥85，现已达成：90.0%、83。
两轮工作分别是句级重聚（A1，86.8%）与跨角色句拆分（A3，90.0%）。
下面保留设计记录备查，**不要再往声纹上堆规则**：

- 教师模板法（逐句 teacher / 非 teacher 二分类）已实现并证伪，
  详见 `docs/PROGRESS.md` 2026-11-19（三）第 1 节；
- 邻域一致性约束（A1'）也已证伪，默认关闭；
- 剩下 19 段错误里，13 段是 student→teacher（朗读腔/短句），6 段是 teacher→student。
  想在 90% 上再进一步，只能引入**内容侧线索**（复述检测、称呼语），声纹已经没有信息增量。

### A3 跨角色句拆分（已完成 2026-11-19，86.8% → 90.0%）

### A1 句级重聚（已完成 2026-11-19，86.8%）

已落地：`src/speaker/recluster.py`、`speaker.recluster.*` 配置、
`scripts/sweep_recluster.py` 离线扫描、`recluster_log.json` 留痕、4 条单元测试。
邻域一致性约束已实现并扫描（`reports/recluster_guard_sweep.md`），**结论：亏本**。
能拦住的 4 处翻面全是改对的，拦住就掉 2.1 pp 角色正确率（86.8%→84.7%）换 8 个话轮。
按"先把老师拎干净"的口径默认关闭（`speaker.recluster.guard_isolated`），代码与测试保留。

另外**话轮天然上不去**：跨角色句还有 28 条（14.9%），按句统计的"句间换人"必然少于
真实换人次数。要拿 85+ 只能先拆跨角色句，不是重聚或调阈值能解决的。

下面是当初的设计记录，保留备查。

现状的聚类发生在 VAD 分块单元上（≤10 s），单元嵌入一错，整段时间轴就翻面。
改成在**句级**再校验一次：

1. `src/speaker/recluster.py` 新增 `relabel_by_centroid(audio, sr, segments, centroids, min_sim)`：
   对每条 ASR 句取音频切片 → CAM++ 嵌入 → 与各簇心算余弦；
2. 只对 `top1 - top2 < margin`（建议 0.08）或 `top1 < sim_floor`（建议 0.45）的句子重赋标签；
3. 改过的句子写入 `recluster_log.json`（句 id、原标签、新标签、两个相似度），**留痕**，
   便于在报告里写"共修正 N 句"而不是"整体变好了"；
4. 入口放在 `tokens_to_segments` 之后、`merge_short_segments` 之前，配置键
   `speaker.recluster.enabled / margin / sim_floor / min_seg_s`，同步加进 `src/config.py` 白名单。

注意：短句（<1.5 s）嵌入不稳，`min_seg_s` 必须保留，短句沿用它所在时间邻域的标签。

### A2 按角色切换切句（已完成，`metrics.split_at_turn` 默认开启）

`Utterance.words` 已带逐字时间戳，`units[].speaker` 也在。当一句内部逐字标签发生
teacher→student 变化时，在该字之前切开。这一步直接打掉跨角色句和话轮缺口，
不依赖任何新模型，风险最低。

### 验收

`eval_vs_ref.py` 同一套真源对比 v5 基线；A1、A2 分开做 A/B，别一次改两件事。
另外把 `speaker_conf` 换成 **margin（top1−top2）**——已证伪：`speaker_conf ≥0.9` 的桶
错误率 5.7%，反而高于 0.6–0.9 桶的 2.9%，它不能当置信度用。

---

## 4. 方向 B：E1–E6 正式数值（P0，考核硬要求）

现在能立刻给出数值的只有三组的一半。建议按"能出数就先出"的顺序：

| 编号 | 变量 | 状态 |
|---|---|---|
| E1 | 分块策略 | ✅ 自适应 CER 2.43% vs 固定 30 s 12.63% / 60 s 15.81%（但固定 60 s 的 CONF 最低——见 5.2 的陷阱） |
| E2 | 聚类方式 | ✅ 角色 86.8/87.4%，CER 2.43/3.10% |
| E3 | 增强门控 | ✅ none/gated 均 2.43%，full 4.49% |
| E4 | 噪声鲁棒性 | ✅ 0/5/10/15 dB 曲线；门控在 5 dB 上 −0.48 pp |
| E5 | 识别模型 | ✅ Paraformer 2.43% vs SenseVoice 12.52%（同分块；后者缺词级时间戳，见 5.5） |
| E6 | 端到端效率 | ✅ RTF 0.078、显存 3384 MB（无噪） |

原始数字与结论已写进 `docs/EXPERIMENTS.md` 第 5.1–5.4 节，图表脚本口径见同文件第 4 节。

产出规范沿用 `docs/EXPERIMENTS.md`：每组落 `exp/E*/config.yaml` + `metrics.json` +
`predictions/` + `run.log`，图表由 `scripts/make_tables.py` 从 metrics 生成，不手抄。

**红线**：`asr.backend=mock` 的任何数字都不得进报告。历史上已经踩过一次。

---

## 5. 方向 C：第二份真源 L6（P1，半天）

L6《匆匆》有 4 位说话人 + 课末旁白，是"教师主导"这一假设的反例，也是最容易在答辩
被问到的场景（"换个老师还准吗"）。

做法已成熟，照抄 L5 流程：`make_annotation_sheet.py` 出表 → 人工校 → `annot_to_ref.py`
→ `align_ref.py` → `eval_vs_ref.py`。人工成本约 2 小时（197 行的量级）。

顺带修正一处表述：L5 学生侧标注用了 spk2–spk8 共 8 个标签，**学生人数只能写"至少 N 人"**，
报告里不能写"本课 2 位学生"。

---

## 6. 方向 D：交付线（P0，3–4 天）

| 事项 | 现状 | 动作 |
|---|---|---|
| 报告正文 | 未开始，模板在 `docs/course/考核报告模板.md` | 按 `docs/PLAN.md` 第 8 章写，正文 ≥3000 字；`docs/RELATED_WORK.md` 已有 10 组检索可直接进"相关工作" |
| 参考文献 | 0 篇 | 需 ≥8 篇、外文 ≥3 篇；RELATED_WORK 里每条都带出处，补全格式即可 |
| 演示视频 | 未开始 | 3–5 min：上传 40 min 音频 → 进度 → 四图 → 导出 SRT/CSV |
| 一键复现 | 散在 6 个脚本 | 新增 `scripts/reproduce_all.py`，串起 run → align → eval → compare → 制表 |
| 数据说明 | 无 | 采集条件、时长、授权、脱敏；L1–L6 为公开课实录，需写明来源与用途 |

M6 网页端已实机验证可用（`python -m src.app.webapp`），录视频前建议先走一遍 40 min 全流程，
确认进度条与显存不炸。

---

## 7. 方向 E：工程清理（P2，半天）

- `outputs/` 下有 12 个历史目录（`interact*`、`tune_pause*`、`repro_check` 等），
  只保留 v3（对照）、v5（当前）、`ab_v5_nosplit` 三套，其余删除——报告引用的数值都在 `reports/`。
- `work/` 已 1.4 GB，全是可再生的 16 kHz wav（源文件在 `data/lecture/*.mp3`），可整目录清空。
- `requirements.txt` 需按实测版本锁死（torch / funasr / modelscope / gradio 见 README 第 5 节）。
- README 的模块状态表要补上"评测/真源"两行，避免下一个人以为还没有基准。

---

## 8. 可选扩展：广西口音鲁棒性（P3）

`docs/PLAN.md` 2.3 节的可选加分项，2 人日。只有在拿到桂柳方言或粤语的课堂片段后才启动，
否则宁可把 A、B 两个方向做扎实。

---

## 9. 建议顺序

| 顺序 | 事项 | 预估 | 完成判据 |
|---|---|---|---|
| 1 | ~~A1' 邻域一致性约束~~ | 已做，**结论是亏本**：拦住 4 处翻面全是改对的（86.8%→84.7%），默认关闭 | — |
| 2 | **老师专项**：逐句二分类 teacher/非 teacher | 1 天 | `teacher→student` 混淆 ≤5 段 |
| 3 | ~~B 的 E2 / E6~~ | 已出数（角色 86.8/87.4%、CER 2.43/3.10%、RTF 0.036、3384 MB） | ✅ |
| 4 | ~~D 一键复现脚本~~ | `scripts/reproduce_all.py` 已落地并验证 | ✅ |
| 5 | C L6 真源（二分类：老师/学生，旁白排除） | 0.5 天 + 1.5 h 人工 | 第二份 ref + eval 报告 |
| 6 | B 的 E1 / E3 / E4 / E5 | 2–3 天（多为机时） | 六组齐全，表图由脚本生成 |
| 7 | D 报告 + 视频 | 3 天 | 正文 ≥3000 字，视频 3–5 min |
| 8 | E 清理 | 0.5 天 | outputs 只留三套 |

## 10. 交接注意（都是踩过的坑）

1. **后端显式指定**。漏 `--set asr.backend=paraformer` 会静默退回 mock，跑得飞快、数字全假。
2. **`ref_aligned*.json` 不可跨运行**。它绑定某次运行的逐字时间戳。
3. **VAD 边界差 1 帧（10 ms），教师时长占比能摆动 6–7 个百分点**。任何时长类指标跨运行比较前，
   先确认 VAD 指纹一致（`scripts/diag_speakers.py` 可查）。
4. **`speaker_conf` 非单调**，只能当粗筛；要置信度用 top1−top2 的 margin。
5. **拆句必须拿到说话人标签后再做**。在 `tokens_to_segments` 里提前合并会把学生应答并进教师句。
6. **设问只打标不删**。默认 `metrics.self_question_filter: false`，开了会删掉 64% 的真提问。
7. **报告口径**：DER 的 MISS/FA 只在同一套参考时刻下可比；分段级角色正确率和帧级 CONF 是两个口径，
   不要混着写。
