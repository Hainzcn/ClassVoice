# 模块接口契约

供 5 人并行开发使用：接口先定、实现后填。任何人改动本节列出的签名，
必须同步更新本文件与 `src/pipeline.py` 的调用处。

分工对应关系（PLAN 7.1）：

| 角色 | 负责模块 | 本文档章节 |
|---|---|---|
| 组长 / 系统集成 | `pipeline.py`、`config.py`、`scripts/*` | §0 §6 |
| 音频前端 | `preprocess/`、`segment/`、`enhance/`（改进点 A、C） | §1 §2 §4 |
| 说话人日志 | `speaker/`（改进点 B）、RTTM 标注组织 | §3 |
| 识别与评测 | `asr/`、`evaluate/`、实验执行 | §5 §7 |
| 呈现与文档 | `metrics/`、`app/`、报告与视频 | §6 |

---

## §0 配置对象（所有人依赖）

```python
cfg = load_config(path: str | Path | None, overrides: list[str] | None = None) -> Cfg
cfg.get_path("speaker.clustering.distance_threshold", default) -> Any
cfg.to_dict() -> dict          # 写 config_used.json
```

约定：**模块内部不得出现硬编码阈值**，所有可调参数经 `get_path` 从配置读取，
并在 `configs/base.yaml` 中给出带注释的默认值。新增参数必须同时补默认值。

---

## §1 预处理（`src/preprocess/audio.py`）

```python
probe(path) -> AudioInfo
decode(path, sample_rate=16000) -> np.ndarray(float32, [-1,1])
write_wav(path, audio, sample_rate) -> Path
read_wav(path) -> (np.ndarray, int)
preprocess(path, sample_rate, *, target_loudness_db, peak_limit_db,
           trim, trim_threshold_db, trim_tail_s, cache_dir) -> dict
    # 返回 {"audio", "sample_rate", "offset_s", "info", "stats", "wav_path"}
stft(audio, n_fft=512, hop_len=160) -> np.ndarray(complex)
istft(spec, n_fft=512, hop_len=160, length=None) -> np.ndarray(float32)
```

- 解码只依赖 ffmpeg 命令行；`decode` 失败抛 `AudioError`。
- `preprocess` 内部保证输出为 16 kHz 单通道、已归一化、长度与 `duration_s` 一致。

## §2 端点检测与分块（`src/segment/`）

```python
# vad.py
detect_speech(audio, sample_rate, cfg, backend=None) -> list[SpeechRegion]
energy_vad(audio, sample_rate, **params) -> list[SpeechRegion]
merge_regions(regions, min_gap_s=0.0) -> list[SpeechRegion]
regions_to_mask(regions, n_frames, hop_s) -> np.ndarray(bool)
speech_coverage(regions, total_s) -> float

# chunker.py
build_units(audio, sample_rate, regions, max_subunit_s=10.0) -> list[Unit]
make_chunks(audio, sample_rate, units, cfg) -> list[Chunk]
adaptive_chunks(units, *, min_chunk_s, max_chunk_s,
                min_boundary_silence_s, long_pause_s) -> list[Chunk]
fixed_window_chunks(total_s, window_s, hop_s) -> list[Chunk]
chunk_quality(chunks, regions) -> dict
```

契约：

1. `regions` 按时间升序、互不重叠。
2. `units` 覆盖全部语音，`Unit.speaker` 由 §3 回填（初值 -1）。
3. `chunks` 互不重叠；边界必须落在 `regions` 的间隙或区间内低能量点。
4. `Chunk.reason ∈ {start, switch, long_pause, max_len, window, end, short_*}`。

## §3 说话人（`src/speaker/`）

```python
# embed.py
embedder = get_embedder(cfg, sample_rate)
embedder.embed(audio, sample_rate, segments: list[tuple[float,float]]) -> np.ndarray(n, dim)
    # 无效/过短段返回零向量（下游据此判为未分配）

# cluster.py
result = cluster_speakers(emb, durations, *, distance_threshold, max_speakers,
                          linkage_method, hierarchical, long_seg_s,
                          short_assign_threshold, merge_threshold) -> ClusterResult
    # ClusterResult.labels: np.ndarray(int)，-1 = unknown
    # ClusterResult.info: 含 n_unknown_segments / unknown_ratio / strategy
smooth_labels_by_time(labels, starts, ends, max_gap_s=0.4, min_island_s=0.6) -> np.ndarray
relabel_by_duration(labels, durations) -> np.ndarray

# rttm.py
units_to_turns(units, labels, *, max_gap_s, min_turn_s, include_unknown=False) -> list[Turn]
write_rttm(path, turns, file_id, texts=None) -> Path
read_rttm(path) -> list[Turn]
speaker_summary(turns, total_s) -> dict
```

契约：

1. `labels` 与 `segments` 一一对应、等长。
2. 标签必须连续（0..K-1），`-1` 表示 unknown；`spk` 编号规则为 `spk{label+1}`。
3. 聚类不得使用绝对时间信息（否则无法迁移到不同长度的录音）。

## §4 增强（`src/enhance/gate.py`）

```python
estimate_snr_db(audio, sample_rate, **params) -> float
spectral_gate(audio, sample_rate, *, n_fft, hop_len, oversubtraction,
              spectral_floor, noise_percentile, smooth) -> (np.ndarray, dict)
apply_gating(audio, sample_rate, cfg, snr_db=None) -> dict
    # 返回 {"audio", "mode", "snr_db", "applied", "reason", "stats", ...}
```

契约：`apply_gating` 不得改变信号长度；`mode=none` 时原样返回并令 `applied=False`。

## §5 识别（`src/asr/`）

```python
class ASRBackend(Protocol):
    name: str
    def transcribe(self, audio: np.ndarray | str, sample_rate: int,
                   offset: float = 0.0) -> list[ASRSegment]

get_backend(cfg, script: Sequence[dict] | None = None) -> ASRBackend
merge_segments(segments, max_gap_s=0.25) -> list[ASRSegment]
normalize_text(text) -> str
```

契约：

1. 返回时间戳**必须是全局时间轴**（已加 `offset`），单位秒。
2. 句子按时间升序；`end > start`。
3. 置信度 ∈ [0,1]；无法给出时填 1.0 并在文档中说明（当前 Paraformer 即如此）。
4. 后端自报 `name`；`name == "mock"` 会被标记 `simulated=true` 并拦截实验脚本；
   `asr.allow_mock=false`（默认）时直接抛 `BackendUnavailable`，不允许静默回退。
5. `ASRSegment` 除 `start/end/text/confidence` 外还带对齐相关字段：
   `words: list[Word]`、`word_spans: list[WordSpan]`、`timestamp_source: str`、
   `alignment_confidence: float|None`、`alignment_fallback: bool`。
   ASR 后端只需填 `words`；其余由对齐层（§10）写。
6. 批量入口 `transcribe_batch(audio_list, sample_rate, offsets)` 可选：不实现则
   `src/runtime/batching.run_batched` 自动退回逐条，且不得改变输出顺序。

## §6 指标与导出（`src/metrics/`）

```python
build_utterances(segments, turns, *, min_duration, particles, prefixes) -> list[Utterance]
compute_metrics(utterances, turns, total_s, cfg) -> dict   # 见 ARCHITECTURE 3.7
timeline_matrix(turns, total_s, bin_s=1.0) -> dict
export_all(out_dir, utterances, metrics, meta, timeline=None, max_chars=32) -> dict[str, str]
```

契约：`metrics` 必须可直接 JSON 序列化（numpy 标量需 `round(float(...))`）；
新增字段须在 `docs/ARCHITECTURE.md` §3.7 登记口径。

## §7 评测（`src/evaluate/`）

```python
compute_der(ref_turns, hyp_turns, total_s, *, hop_s=0.01,
            collar_s=0.0, ignore_overlap=True) -> dict
speaker_error_breakdown(ref_turns, hyp_turns, total_s, hop_s=0.01) -> dict
compute_cer(ref_text, hyp_text) -> dict
compute_cpcer(ref_units: list[TextUnit], hyp_units: list[TextUnit]) -> dict
boundary_f1(ref_regions, hyp_regions, tolerance_s=0.2) -> dict
segment_iou(ref_regions, hyp_regions, iou_threshold=0.5) -> dict
evaluate_result(result, *, ref_turns, script, ref_vad) -> dict
evaluate_against_ref(result, ref, *, hop_s=0.01, collar_s=0.0, scope="full") -> dict
load_ref(path) -> dict; slice_ref(ref, t0, t1) -> dict; ref_overlap_regions(ref) -> list
aggregate(rows) -> dict     # 均值/标准差
```

契约：指标为空时返回 `None` 而不是 0，避免"缺失"被误读为"完美"。
`evaluate_against_ref` 是扩展实验的统一打分入口（E7–E11 共用）：输出 CER / cpCER /
分段级角色正确率 / CONF / DER（excluding+including）/ MISS / FA / 话轮切换 /
跨角色句比例 / overlap 指标 / RTF / 峰值显存；不支持的项返回 `None` + `reason`。

## §8 编排（`src/pipeline.py`）

```python
run_pipeline(audio_path, cfg, out_dir=None, *, script=None, logger=None,
             save_intermediate=True, ref_vad=None) -> PipelineResult
```

契约：

1. 必须写出 `metrics.json` / `transcript.*` / `diarization.rttm` / `chunks.json` /
   `units.json` / `config_used.json` / `run.log`（重叠开启时另加 `overlap.json`，
   对齐开启时另加 `alignment.json`）。
2. `timings` 至少含 preprocess / vad / speaker / chunking / asr / metrics / total。
3. 任何一层抛异常都应带上模块名与关键参数，便于定位（当前用日志 + 原始异常栈）。
4. `meta` 必须包含可追溯信息：`backends`（各后端 name/version/device）、
   `alignment` / `overlap_detector` / `punctuation` / `resources` / `runtime`
   （cache、asr_batch）、`environment`（git_commit、torch、cuda、gpu_name）、
   `audio_hash`；`config_used.json` 额外附 `_resolved_backends` 与 `_overrides`。
5. `pipeline` **不得**硬编码后端分支：VAD/ASR/声纹/聚类/标点/对齐/重叠全部来自
   `resolve_backends(cfg)`，新增后端只注册不改 `pipeline`。
6. 能力不足必须显式下传：无词级时间戳时强制关闭 `metrics.split_at_turn` 与
   `speaker.resegment`，并写入 `quality.capability_gating` 与 bundle notes。

## §9 后端注册与能力描述（`src/backends/`）

```python
@dataclass(frozen=True)
class BackendSpec:
    name: str; version: str; device: str; kind: str; license: str
    supported_sample_rates: tuple[int, ...]
    supports_word_timestamps: bool; supports_streaming: bool; supports_batching: bool
    notes: str
    def to_dict() -> dict; def supports(sr: int) -> bool; def require_sample_rate(sr) -> None

class BackendUnavailable(RuntimeError):   # 缺依赖 / 缺权重 / 未授权
    def __init__(kind, name, reason, hint="") -> None
class CapabilityError(RuntimeError): ...  # 能力不足，如上 int8 精度

resolve_backends(cfg, script=None, sample_rate=16000) -> BackendBundle
BackendBundle.records() -> dict[str, dict]      # 写 meta["backends"]
BackendBundle.describe() -> dict[str, str]
BackendBundle.capabilities() -> dict            # word_timestamps / streaming / batching / ...
describe_specs(bundle) -> list[dict]
```

契约：

1. `BackendSpec.license` 必填（报告需标注许可证），未知填 `"unknown"` 并说明。
2. 后端缺失**不得**静默替换：`build_*` 抛 `BackendUnavailable(reason, hint)`，
   `pipeline` 只负责如实记录（`meta.fallbacks`）或向上抛出。
3. `backends.*` 配置段是唯一后端选择入口；旧的 `vad.backend` / `asr.backend` /
   `speaker.backend` 仍兼容，命令行 `--set` 优先级最高。
4. `mock` 后端必须 `asr.allow_mock=true` 才允许构造，否则抛 `BackendUnavailable`。

## §10 强制对齐（`src/alignment/`）

```python
align(audio, text, language, initial_timestamps) -> AlignmentResult
# AlignmentResult: characters[CharSpan], words[WordSpan], start, end,
#                  confidence, source, backend, fallback_reason, meta

align_segments(segments, audio, sample_rate, aligner, *, min_confidence=0.5,
               fallback_to_asr=True, cache=None) -> dict   # 统计
build_aligner(cfg) -> Aligner | None
```

契约：

1. **只给时间戳，不改文本**：字符拼接必须与 `seg.text` 逐字相等（标点允许零宽）。
2. 字符时间单调不减；`start < end`；越界不得超出 `interval`（给了 `interval` 时）。
3. 失败必须留痕：回退时 `fallback_reason` 非空、`seg.alignment_fallback=True`、
   `seg.timestamp_source="asr_timestamp"`，绝不抛异常中断主链路。
4. `confidence < min_confidence` 视为低置信，按 `fallback_to_asr` 决定是否回退。
5. `source` 取值：`asr_word` / `acoustic_activity` / `ctc_forced_align` /
   `asr_timestamp`（回退）。

## §11 重叠语音（`src/speaker/overlap.py` + `src/evaluate/overlap.py`）

```python
@dataclass(frozen=True)
class OverlapRegion:
    start: float; end: float; confidence: float; speakers: tuple[str, ...]

detect(audio, sample_rate, segments=..., turns=...) -> list[OverlapRegion]
build_overlap(cfg) -> OverlapDetector        # Disabled / Heuristic / Pyannote
overlap_mask(regions, total_s, hop_s) -> np.ndarray
exclusive_durations(regions, turns, total_s) -> dict   # 教师/学生/无人归属时长

overlap_stats(regions, total_s) -> dict      # ratio / duration / count / average
overlap_detection_scores(ref_regions, hyp_regions, total_s) -> dict  # P/R/F1
compute_der_overlap(ref_turns, hyp_turns, total_s, *, hyp_overlap=None,
                    collar_s=0.0, hop_s=0.01) -> dict
```

契约：

1. 重叠区内**不得**强行指定唯一说话人：`Utterance.speakers` 允许多值，
   `overlap_unresolved=true`，`attribution_confidence` 相应下调。
2. 关闭检测时所有重叠指标返回 `None` + `reason`，不得填 0。
3. `compute_der_overlap` 必须同时给出 excluding / including overlap 的 DER，
   以及与重叠相关的 MISS / FA / CONF 分解。
4. `evaluate/overlap.py` 不使用 `src/speaker/overlap.py` 之外的检测逻辑（保证评测
   与被评系统口径一致）。

## §12 运行时优化（`src/runtime/`）

```python
cache_key(audio_hash, model_name, model_version, config_hash, sample_rate,
          interval) -> str
ResultCache(root, enabled=True) -> .get_or_compute(key, fn) / .stats()
CachedEmbedder(embedder, cache) -> 同接口，切片内容哈希去重
chunk_batches(items, batch_size) -> list[list]
run_batched(batched_call, single_call, items, batch_size) -> list   # 保序 + 失败退回逐条
MemoryTracker() -> .peak() / .summary(); release_models(*models); offload_to_cpu(model)
```

契约：

1. 缓存键**必须**包含音频哈希 + 模型名 + 模型版本 + 配置哈希 + 采样率 + 音频区间；
   任一变化必须 miss（有单测）。
2. 批处理**不得**改变输出顺序与内容；批量失败时逐条重跑，结果与逐条一致。
3. 缓存默认关闭（`runtime.cache.enabled=false`），保证首次基线可复现；
   开启后 ASR 走逐块推理以保命中率，`meta.runtime` 记录 hits/misses。
4. 优化不得破坏全局坐标、接缝去重、句级重聚、跨角色拆分与可追溯性；
   显存释放/offload 必须在所有推理完成后进行。


## §13 两轮语义校正（`src/semantic/`）

```python
run_semantic_correction(utterances, turns, cfg, *, logger=None, provider=None) -> SemanticOutcome
# SemanticOutcome: utterances / turns / stats（写 metrics.semantic）/ log（写 review_log.json）

SemanticAgent(cfg, *, provider=None, logger=None).run(utterances, turns) -> SemanticOutcome

class LLMProvider(Protocol):
    name: str; simulated: bool
    def complete_json(*, system: str, user: str, schema: dict,
                      payload: dict, tag: str = "") -> dict

get_provider(cfg, *, min_confidence=0.6) -> LLMProvider   # mock | openai | openai_compatible
```

契约：

1. **不改声学**：不修改音频、原始时间轴、说话人集合；只允许改 `speaker`、
   按已有词级时间戳拆句、删除语气词与标点整理。
2. **两轮分离**：第一轮只输出问题（`Issue`），第二轮只输出动作（`Correction`），
   动作集合固定为 `keep/relabel/split/clean/uncertain`。
3. **结构化校验**：两轮输出都必须过 `semantic/schema.py` 的等价 JSON Schema 校验，
   失败视为 provider 失败。
4. **失败降级**：任何异常都返回**原始** utterances/turns，`stats.degraded=true`
   且带 `degrade_reason`，不得抛异常中断 `run_pipeline`。
5. **双文本**：`Utterance.original`（声学原文）永不丢失，`cleaned` 存整理结果，
   `text` 用哪份由 `semantic.text_mode` 决定；`decision_source` 标记
   `acoustic/semantic/manual`，`needs_review` 标记待人工确认。
6. **关闭零差异**：`semantic.enabled=false` 时 `to_dict()` 不新增任何键，
   CSV 表头不变，`review_log.json` 不生成。
7. **mock 禁用声明**：`provider=mock` 时必须 `simulated=true` 并在日志告警，
   其结果不得作为实验结果。

新增配置项见 `configs/base.yaml` 的 `semantic:` 段（provider / model / 两轮开关 /
min_confidence / max_context_segments / auto_apply_threshold / text_mode 等）。

### 思考强度与请求体（`semantic/providers.py`）

`OpenAICompatProvider.build_body(system, user) -> dict` 是可审计的请求体出口，
**不含密钥**，可以直接打日志。字段随 `semantic.reasoning_style` 变化：

| style | 附加字段 | temperature |
| --- | --- | --- |
| `openai` | `reasoning_effort = low/medium/high` | **省略**（o 系只接受默认值） |
| `deepseek` | `thinking = {"type": "enabled"}` | 保留 |
| `qwen` | `enable_thinking=true` + `thinking_budget` | 保留 |
| `vllm` | `chat_template_kwargs.enable_thinking=true` | 保留 |
| `none` / `effort=off` | 无 | 保留 |

`semantic.response_format: none` 时不发 `response_format`，供不接受该字段的网关使用。
`describe()` 返回 model / base_url / api_key_env / key_present / reasoning_*，
写入 `review_log.json` 的 `provider_spec` 与 `metrics.semantic`，**不含密钥**。

### 网页端（`src/app/webapp.py`）

```python
build_model_overrides(model: dict) -> list[str]      # 界面字段 -> --set 覆盖项（无密钥）
stage_ui_key(api_key) -> str | None                  # 密钥入环境变量 CSR_WEBAPP_SEMANTIC_KEY
clear_ui_key()                                       # run 结束后清除
describe_model_config(model, cfg_path) -> str        # 「检查配置」：本地校验，不联网
process_request(..., model=dict) -> tuple            # 新增 model 参数，其余签名不变
```

密钥安全为硬约束：界面 Key 只进进程环境变量，跑完即 `pop`；不写 yaml / `.env` /
任何输出文件；`_fail_fast_on_missing_key` 在真 provider 缺密钥时立即抛错，
**不静默降级成 mock**。`tests/test_webapp_model_config.py` 里有逐字节搜索产物的断言。

## §14 边界复核、独立时间轴与接缝重识别

三处实现分属三个模块，但共享同一契约：**只在已有换人边界附近动作，不新造说话人，
不越过相邻句**。

```python
# src/speaker/timeline.py
refine_timeline(audio, sample_rate, units, labels, embeddings, embedder, *,
                window_s=1.4, hop_s=0.35, min_similarity=0.54,
                margin=0.16, min_run_s=0.7) -> tuple[list[Turn], dict]
# 第二个返回值 stats 记录切分次数、被拒次数与覆盖不足段数

# src/metrics/boundary_review.py
review_boundaries(utterances, audio, sample_rate, embedder, centroids, *,
                  particles=None, prefixes=None, transcribe=None,
                  term_aliases=None, max_retries=6) -> tuple[list[Utterance], list[dict]]
# 第二项为逐条改动日志，写入 metrics.quality.boundary_review

# src/speaker/boundary_decode.py
revise_speaker_seams(utterances, source_spans, audio, sample_rate, embedder,
                     centroids, transcribe, *, regions=(), transcribe_ctc=None,
                     particles=None, prefixes=None) -> tuple[list[Utterance], list[dict]]
# 每条改动含 applied / reason / 前后时间与文本，未采纳的记 reason
```

契约：

1. `refine_timeline` 的输入 `labels` 必须来自同一批 `embeddings`，否则拒跑；
   覆盖不足的段标 `unknown`，**不得**按最近回合回填（回填会制造高置信度的错标）。
2. `review_boundaries` 只处理 `_timed(u)` 且说话人已在 `centroids` 中的句子；
   返回列表与输入等长或仅做句内拆分，`original` 文本拼回去要等于输入文本；
   `term_aliases`（课文词表）只作用于复核命中的简短问句，不参与角色判定。
3. `revise_speaker_seams` 只在 `speaker_seam_decode=true` 时被调用，且仅处理
   "同一 ASR 跨度内被切开"的相邻异人句对；新时间戳越过左/右邻句、或文本拼回不还原
   原文时，本次改动不采纳并记 `reason`，主链路沿用原结果（失败即降级）。

评测脚本的契约（不属库代码，但接口同样固定）：

```python
# scripts/eval_plain_ref.py
load_plain_ref(path) -> (list[{role, text}], n_aside)   # 只认 "1/2 空格 文本"，# 行为注释
load_run(run_dir, teacher) -> list[{start, end, text, role}]
align(ref, hyp, match_min) -> list[(i, j)]              # 字符双连字单调 DP，允许多行对一句
cer_by_role(ref, hyp) -> dict                          # 每角色 sub/del/ins/dist/acc/recall
evaluate(ref_path, run_dir, teacher, match_min) -> dict # acc / solo_acc / merge_err / cer / coverage

# scripts/eval_cpcer.py
cpcer(ref, hyp) -> dict    # 每角色 ref_chars/hyp_chars/sub/del/ins/dist/cpcer/acc/recall + overall
```

两脚本都只接受 `--ref/--run/--teacher/--json-out`（`eval_plain_ref` 另有 `--match-min`），
默认真源为 `annot/L6_congcong_标注_简表.txt`，默认 `--teacher spk1`。

`eval_plain_ref.py` 的对齐必须满足：得分低于 `match_min` 的配对一律丢弃，
回溯不得"凭位置兜底"造配对（曾因此把零匹配算成匹配）。

---

## §15 端到端分人轨道（`src/mtd/`）

一条与主链**平行**的轨道：输入同一段音频，输出同一口径的产物，区别只是
"一次解码同时给时间/说话人/文本"。默认关闭（`mtd.enabled: false`）。

```python
# src/mtd/parse.py
parse_mtd_text(raw, *, window=0, offset=0.0) -> list[MTDSegment]
merge_adjacent(segs, *, gap_s=0.35, max_utterance_s=25.0) -> list[MTDSegment]
split_long_segments(segs, *, max_chars=40, soft_min_chars=8) -> list[MTDSegment]
# MTDSegment: start / end / text / label(全局) / local_label(Sxx) / window / confidence

# src/mtd/backend.py
MTDTranscriber(model, *, device="auto", dtype="auto", window_s=300.0,
               overlap_s=30.0, max_new_tokens=4096, hotwords="", ...)
MTDTranscriber.load(model, **kw) -> MTDTranscriber      # 按 (路径, device, dtype) 复用
  .transcribe(audio, sample_rate, *, offset=0.0, duration=None, progress=None)
      -> list[MTDSegment]        # 时间已回到整课坐标；duration 用于只跑片段
  .unload() -> None              # 主动还显存（与别的模型串行时）
  .peak_vram_mb / .n_windows / .n_splits

# src/mtd/merge.py
embed_segments(embedder, audio, sample_rate, segs) -> ndarray  # (N, d)，短段为零向量
cluster_two(embs, *, iters=30) -> (labels, centroids)          # 余弦二聚类，最远点初始化
merge_speaker_labels(segs, embs=None, *, unknown_max_cos=0.0) -> MergeReport  # 就地写 seg.label

# src/mtd/resplit.py  （P1b）
pick_pause(words, *, min_pause_s=0.4, max_pause_s=4.0,
           min_half_s=0.5, min_half_chars=3) -> int | None
role_anchors(segs, embs) -> dict[str, ndarray]                  # {"spk1": v1, "spk2": v2}
score_half(vec, anchors) -> (role, margin, best_cos)
decide_split(va, vb, anchors, *, min_cos=0.30, min_margin=0.08,
             current=None) -> tuple[str, str] | None
resplit_on_pause(segs, seg_words, audio, sample_rate, embedder, *,
                 anchors, embs, margins=None, min_pause_s=0.4, max_pause_s=4.0,
                 min_half_s=0.5, min_half_chars=3, min_cos=0.30,
                 min_margin=0.08, max_depth=2) -> ResplitResult
# ResplitResult(segs, embs, margins, stats)；只读入参，返回新列表

# src/mtd/pipeline.py
run_mtd_pipeline(audio_path, cfg, out_dir=None, *, logger=None, limit_s=None,
                 hotwords=None, progress=None, keep_raw=True, raw_segments=None)
# raw_segments 给定则跳过推理（CLI 的 --reuse），只重做合并/归并/文本/导出
```

契约：

1. **产物同口径**：`transcript.json` / `utterances.csv` / `timeline.json` /
   `metrics.json` / `diarization.rttm` 与主链字段一致，`scripts/eval_plain_ref.py`、
   `scripts/eval_cpcer.py` 与网页端不需要任何改动。额外多写 `mtd_segments.json`
   （原始段 + 归并报告 + 切分后段），用于排查"哪一窗、哪个局部标签出的问题"。
2. **只归并、不猜角色**：`merge_speaker_labels` 只做"这些局部标签属于同一个人"，
   不判断谁是老师；角色仍由 `metrics.teacher_role` 的统一打分给出。簇按时长命名
   `spk1`/`spk2`，与主链"时长最大即 spk1"的约定一致。
3. **失败要降级，不要静默**：没有嵌入（`mtd.label_merge: duration`）时报告
   `method="duration"`；输出复读时对半重跑并在 `meta.model.n_splits` 记数；
   窗口数、峰值显存、RTF 一律写进 `metrics.json.meta`。
   `mtd.text_backend` 只认 `mtd` / `align` / 主链 ASR 名；`align` 读
   `mtd.align_run` 下 `transcript.json` 的 `words`（**不是** `asr_segments.json`，
   后者含空档复跑的重复字），按 `mtd.align_tolerance_s`（默认 2.5 s）落到段，
   落不进的段清空——不退回 MTD 文本（实测有幻觉）。
4. **不改变默认行为**：`mtd.enabled` 为 false 时 `run_pipeline` 走原路径，
   与改造前逐位一致（有单测兜底）。
5. **切分只改边界、不改字**：`resplit_on_pause` 按字边界把一段的文本分成两截，
   时间取停顿中点，**不重新识别**（CER 不变）。四个门限任一不满足就保持原段；
   `meta.resplit` 记录每刀的时刻、前后角色、字数，`resplit_depth` 写进
   `mtd_segments.json`。`--reuse` 必须优先读 `mtd_raw.json`（合并前的段）——
   拿 `mtd_segments.json` 复跑会让局部标签失真、两个角色塌成一个（EXPERIMENTS 5.9）。

---

## 附：改动检查清单

提交前自查：

- [ ] 新增阈值写进 `configs/base.yaml` 并加注释
- [ ] 新增/修改公开函数签名 → 更新本文件
- [ ] 新增指标 → 更新 `ARCHITECTURE.md` §3.7 与 `README.md` 模块状态
- [ ] `pytest tests -q` 全绿
- [ ] `python scripts/run_pipeline.py --audio data/synthetic/classroom.wav` 仍能跑通
