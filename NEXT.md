请在现有“课堂录音自动分段与结构化标注系统”基础上，设计并实现一套可复现的改进方案。当前系统采用：

音频预处理
→ VAD
→ 说话人嵌入与聚类
→ 受说话人切换约束的自适应分块
→ Paraformer ASR
→ 句级重聚
→ 跨角色句拆分
→ 教学指标统计

当前主要结果为：CER 约 2.43%，分段级角色正确率约 90%，RTF 约 0.078。请保留现有可工作的主链路，采用增量式改造，并通过 A/B 实验验证每项改进的实际收益。

一、改进目标

重点解决以下问题：

1. ASR 时间戳不够精确，导致句内师生切换位置不稳定；
2. 重叠语音没有被显式建模，普通 DER 会掩盖重叠区域错误；
3. ASR、VAD、标点和说话人模块之间耦合较强，后端替换成本较高；
4. 长音频推理仍有重复计算，显存和运行效率还有优化空间；
5. 当前参数主要在单节 L5 课堂上调优，需要验证跨课堂泛化能力。

二、第一项改进：引入强制对齐和更可靠的词级时间戳

参考 WhisperX 的处理思路，在 ASR 输出之后增加独立的时间对齐层。

要求：

1. 保留当前 Paraformer 的中文识别结果作为主文本；
2. 新增可选的 forced alignment 后端，优先支持 CTC/wav2vec2 类模型；
3. 对 ASR 输出文本进行音素或字符级对齐，获得更精确的：
   - 字符开始时间；
   - 字符结束时间；
   - 词级开始时间；
   - 词级结束时间；
   - 对齐置信度；
4. 如果强制对齐失败，自动回退到 Paraformer 原始时间戳；
5. 在每个 Utterance 和每个 word 中记录：
   - timestamp_source；
   - alignment_confidence；
   - alignment_fallback；
6. 跨角色句拆分必须优先使用对齐后的词级时间戳；
7. 对齐层不能修改识别文本，只能修正时间范围和边界；
8. 评估以下指标：
   - 字符级平均时间误差；
   - 词级边界误差；
   - 跨角色句数量；
   - 话轮切换召回率；
   - 分段级角色正确率；
   - CER 是否受到影响；
   - RTF 和显存变化。

建议接口：

    align(
        audio,
        text,
        language,
        initial_timestamps=None
    ) -> AlignmentResult

其中 AlignmentResult 至少包含：

    characters
    words
    start
    end
    confidence
    source
    fallback_reason

需要增加配置：

    alignment.enabled
    alignment.backend
    alignment.model
    alignment.device
    alignment.min_confidence
    alignment.fallback_to_asr_timestamp

三、第二项改进：增加重叠语音检测和独立评测

参考 pyannote.audio 中的 overlapped speech detection 思路，在 VAD 和说话人日志之外增加重叠语音层。

要求：

1. 将“普通语音活动”和“重叠语音活动”分开建模；
2. 新增 overlap detector 后端，至少支持：
   - pyannote 类模型适配接口；
   - 无模型时的关闭状态；
   - 后续可替换的本地模型接口；
3. 输出重叠区域：

    OverlapRegion(
        start,
        end,
        confidence,
        speakers
    )

4. 对重叠区单独统计：
   - overlap_ratio；
   - overlap_duration；
   - overlap_count；
   - average_overlap_duration；
   - overlap_detection_precision；
   - overlap_detection_recall；
   - overlap_detection_f1；
5. DER 评估中同时输出：
   - excluding-overlap DER；
   - including-overlap DER；
   - overlap-specific MISS；
   - overlap-specific FA；
   - overlap-specific CONF；
6. 对教学指标增加明确口径：
   - 普通语音时长；
   - 重叠语音时长；
   - 教师独占时长；
   - 学生独占时长；
   - 无法唯一归属的重叠时长；
7. 重叠区域不能强行指定为单一说话人；
8. 字幕和转写表中应允许一个时间区间对应多个 speaker；
9. 如果 ASR 只输出单一文本，应标记为：
   - overlap_unresolved=true；
   - attribution_confidence 降低；
10. 需要新增重叠语音 A/B 实验：
    - 关闭 overlap detector；
    - 开启 overlap detector；
    - 开启 overlap detector + 词级时间分配；
11. 分析重叠检测对以下指标的影响：
    - DER；
    - CONF；
    - 话轮切换；
    - 教师占比；
    - 学生应答延迟；
    - 提问召回率。

建议新增模块：

    src/speaker/overlap.py
    src/evaluate/overlap.py

四、第三项改进：重构为可替换的模型组合后端

参考 FunASR 的模型组合和 AutoModel 思路，将系统中的模型后端统一抽象。

要求：

1. VAD、ASR、标点、强制对齐、声纹嵌入、聚类、重叠检测分别定义接口；
2. 每个后端都必须提供：
   - name；
   - version；
   - device；
   - supported_sample_rates；
   - supports_word_timestamps；
   - supports_streaming；
   - supports_batching；
   - license；
3. 统一配置驱动，不允许在 pipeline.py 中写死模型分支；
4. 至少保留以下后端：
   - energy VAD；
   - FSMN-VAD；
   - Silero VAD；
   - MFCC speaker embedding；
   - CAM++ speaker embedding；
   - Paraformer ASR；
   - Whisper/faster-whisper ASR；
   - rule-based punctuation；
   - CT-Punc；
   - disabled overlap detector；
5. 每次运行必须在 config_used.json 和 metrics.json 中记录：
   - 所有后端名称；
   - 模型名称；
   - 模型版本；
   - Git commit；
   - Python 和 PyTorch 版本；
   - CUDA 版本；
   - 推理设备；
   - 是否使用 mock；
   - 是否发生 fallback；
6. 禁止真实实验静默回退到 mock；
7. 如果指定真实模型但模型不存在，应直接报错并给出安装或下载提示；
8. 将模型能力不足显式传递给下游，例如：
   - 没有词级时间戳时禁止启用跨角色精细切句；
   - 没有 overlap detection 时，重叠指标标记为 unavailable；
   - 没有流式能力时禁止宣称支持实时处理；
9. 将模型选择从代码逻辑中分离为配置，例如：

    backends:
      vad:
        name: fsmn
        model: iic/speech_fsmn_vad_zh-cn-16k-common-pytorch
      speaker:
        name: campplus
        model: iic/speech_campplus_sv_zh-cn-16k-common
      asr:
        name: paraformer
        model: iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch
      punctuation:
        name: ct_punc
      alignment:
        name: wav2vec2_ctc
      overlap:
        name: disabled

五、第四项改进：吸收高 Star 项目的部署优化

参考 faster-whisper、Silero VAD 和 WeNet 的工程优化方式。

要求：

1. ASR 分块支持 batch inference；
2. 对可兼容的模型增加：
   - FP16；
   - INT8；
   - int8_float16；
   - ONNX Runtime；
3. VAD 尽量采用轻量模型，并允许 CPU/ONNX 部署；
4. 长音频处理采用流水线并行：
   - VAD 和音频切片可提前执行；
   - ASR 块级推理可批处理；
   - 声纹嵌入可批量计算；
   - 后处理与导出不要阻塞 GPU 推理；
5. 增加缓存机制：
   - 音频解码缓存；
   - VAD 结果缓存；
   - speaker embedding 缓存；
   - ASR 结果缓存；
   - alignment 结果缓存；
6. 缓存键必须包含：
   - 输入音频哈希；
   - 模型名称；
   - 模型版本；
   - 配置哈希；
   - 采样率；
   - 处理区间；
7. 避免同一音频在重聚和重分段阶段重复提取相同声纹特征；
8. 将句内滑窗声纹计算改为批量提取；
9. 增加显存管理：
   - 模块按需加载；
   - 推理后释放不再使用的模型；
   - 对大模型增加 CPU offload 选项；
   - 记录峰值显存；
10. 增加效率实验：
    - 单块推理耗时；
    - 总耗时；
    - RTF；
    - 峰值显存；
    - CPU 内存；
    - GPU 利用率；
    - batch size 对速度和精度的影响；
    - FP16/INT8 对 CER 和角色归属的影响；
11. 必须保证优化后不破坏：
    - 时间戳全局坐标；
    - 接缝去重；
    - 句级重聚；
    - 跨角色句拆分；
    - 评测结果可追溯性。

六、实验设计

新增至少五组实验：

E7：时间对齐

    baseline: Paraformer 原始时间戳
    improved: Paraformer + forced alignment

E8：重叠语音

    baseline: 不检测 overlap
    improved: overlap detector
    improved+: overlap detector + 多说话人归属

E9：模型后端替换

    FSMN / Silero VAD
    CAM++ / ECAPA speaker embedding
    Paraformer / faster-whisper
    规则标点 / CT-Punc

E10：部署优化

    batch size = 1 / 4 / 8
    fp32 / fp16 / int8
    CPU / CUDA / ONNX

E11：跨课泛化

    在 L5 上调参；
    冻结所有参数；
    在 L6 或新的独立课堂录音上验证；
    禁止根据验证集结果再次调参后把结果作为正式泛化结果。

每组实验至少报告：

    CER
    cpCER
    分段级角色正确率
    CONF
    DER
    MISS
    FA
    话轮切换
    跨角色句比例
    overlap_ratio
    overlap_f1
    RTF
    峰值显存
    失败样例数

七、实现原则

1. 不要一次性替换全部模型；
2. 每次只引入一个改动，并保留可关闭开关；
3. 所有新参数写入 YAML；
4. 所有模型输出写入中间产物；
5. 所有实验由脚本自动生成表格；
6. 不允许手工修改实验数字；
7. 不允许 mock 数字进入正式报告；
8. 对无法支持的指标输出 null 和原因；
9. 对模型许可证进行记录，避免把非商业模型作为产品默认依赖；
10. 新增单元测试和至少一条真实音频集成测试；
11. 最终输出一份改进前后对比报告，明确说明哪些改动有效、哪些改动没有收益。

八、预期交付物

新增或修改：

    src/alignment/
    src/speaker/overlap.py
    src/backends/
    src/runtime/
    configs/E7_alignment.yaml
    configs/E8_overlap.yaml
    configs/E9_backends.yaml
    configs/E10_runtime.yaml
    configs/E11_cross_lesson.yaml
    scripts/run_extended_experiments.py
    reports/model_comparison.md
    reports/alignment_compare.md
    reports/overlap_compare.md
    reports/runtime_compare.md
    reports/cross_lesson_generalization.md

最终报告必须回答：

1. 强制对齐是否真的降低了边界误差；
2. overlap detection 是否改善了课堂互动分析；
3. 哪些模型适合当前中文课堂场景；
4. 哪些模型虽然 Star 高，但受许可证、模型大小或中文适配限制不适合直接采用；
5. 部署优化是否在保持 CER 和角色正确率的同时降低了 RTF 和显存；
6. 当前方法在跨课堂、朗读腔、极短应答和重叠语音上的真实限制。