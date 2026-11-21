# 流水线多层时间轴

`scripts/visualize_pipeline.py` 是一个不依赖网页端的离线可视化入口。它接收原始音频和原始时间区间，截取该区间后调用同一个 `src.pipeline.run_pipeline`，再把各阶段产物画到同一条时间轴上。图的横坐标仍是原始音频时间，便于对照播放器或人工标注。

```powershell
python scripts/visualize_pipeline.py `
  --audio data/lecture/L6_congcong_50pct.mp3 `
  --start 50 --end 70 `
  --config configs/base.yaml `
  --out outputs/l6_50_70_timeline.png
```

图中每一行是一个处理阶段：

| 行 | 数据来源 | 作用 |
|---|---|---|
| VAD 语音区间 | `vad.json` | 检查端点检测是否吞掉语音或把静音当语音 |
| 分析单元 | `units.json` | 检查用于声纹聚类的最小单元及其初始标签 |
| 自适应分块 | `chunks.json` | 检查送入 ASR 的块边界和切分原因 |
| 说话人时间轴 | `diarization.rttm` | 使用固定颜色显示 `spk1/spk2/...` 的连续说话回合 |
| ASR 句段 | `asr_segments.json` | 检查识别后句段覆盖和漏识别空档 |
| 对齐置信度 | `alignment.json` + `transcript.json` | 颜色透明度表示对齐置信度，便于定位时间漂移 |
| 最终断句 | `transcript.json` | 颜色表示最终说话人，条内显示短文本 |
| 重叠语音 | `overlap.json` | 标出不应强行归属单一说话人的区域 |
| 漏识别复核 | `metrics.json` | 标出 VAD 有语音但 ASR 首轮遗漏且最终采纳的修复区间 |

脚本默认同时生成同名 `.json` 清单，记录运行目录、时间范围和图中阶段。若已经有一次完整运行，可以传 `--run-dir` 直接绘图，不会重新加载模型。

为支持离线绘图，主流程现在额外保存 `vad.json` 和 `asr_segments.json`；这两个文件只记录时间轴事实，不改变识别结果。

**尚未入图的两层。** 独立声学时间轴（`speaker.timeline.enabled=true` 时另存 `diarization_acoustic.rttm`）
与短话轮边界复核 / 接缝重识别（结果写在 `metrics.json` 的 `quality.boundary_review`）目前只在数据层落盘，
没有对应的图行。要查这两层，直接读 RTTM 与 `quality.boundary_review` 的逐条 `changes`，或看
`tests/test_boundary_decode.py` 里的最小复现样例。
