# E9 模型后端替换（哪些模型适合中文课堂）

> 本文件由 `scripts/make_extended_reports.py` 依据实验产物生成，数字不可手工修改。

数据来源：
- `exp_ext/E9/rows.json`

课堂：L5；区间：[300.0, 1500.0]

| 变体 | 说明 | CER % | cpCER % | 分段级角色正确率 % | CONF % | DER % | MISS % | FA % | 话轮切换 | 跨角色句比例 % | overlap_ratio % | overlap F1 | RTF | 峰值显存 MB | 失败样例 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| vad_fsmn | FSMN-VAD（基线） | 4.83 | 107.27 | 7.14 | 3.68 | 26.74 | 13.41 | 9.65 | 32.00 | 14.29 | null | null | 0.09 | 2433.90 | 0.00 |
| vad_silero | Silero VAD（ONNX/torch.hub） | 8.57 | 107.01 | 7.14 | 4.12 | 23.92 | 15.30 | 4.51 | 32.00 | 19.10 | null | null | 0.08 | 4654.80 | 0.00 |
| spk_mfcc | MFCC 超矢量声纹 | 6.44 | 126.39 | 45.24 | 33.93 | 52.99 | 14.15 | 4.91 | 0.00 | 17.65 | null | null | 0.03 | 2406.90 | 0.00 |
| asr_whisper | faster-whisper small | 32.00 | 110.86 | 7.14 | 3.10 | 28.37 | 20.86 | 4.41 | 32.00 | 4.55 | null | null | 0.09 | 1205.10 | 0.00 |
| punc_rule | 规则化标点（无 CT-Punc） | 4.78 | 107.22 | 9.52 | 3.40 | 35.37 | 22.81 | 9.16 | 30.00 | 5.51 | null | null | 0.06 | 1350.60 | 0.00 |

## 相对基线的变化

| 变体 | CER | 角色正确率 | CONF | DER | RTF |
| --- | --- | --- | --- | --- | --- |
| vad_silero | +3.74（退步） | +0.00（持平） | +0.44（退步） | -2.82（改善） | -0.01（改善） |
| spk_mfcc | +1.61（退步） | +38.10（改善） | +30.25（退步） | +26.24（退步） | -0.05（改善） |
| asr_whisper | +27.17（退步） | +0.00（持平） | -0.58（改善） | +1.63（退步） | +0.00（退步） |
| punc_rule | -0.05（改善） | +2.38（改善） | -0.27（改善） | +8.62（退步） | -0.03（改善） |

> **读法提醒**：本区间的真源几乎全是学生朗读，系统按说话时长推出的"教师"必然错，因此「角色正确率」这一列在这里**不能用来比较后端优劣**（`spk_mfcc` 那 +38 pp 是切片特性，不是声纹变好了）；判型请看 CER / DER / RTF / 显存四项。

## 许可证与体量（配置里登记的值）

| 后端 | 模型 | 许可证 |
| --- | --- | --- |
| vad:fsmn | `iic/speech_fsmn_vad_zh-cn-16k-common-pytorch` | Apache-2.0 (FunASR / ModelScope 权重) |
| asr:paraformer | `iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch` | Apache-2.0 (FunASR)；权重为 ModelScope 模型许可，商用需自行确认 |
| speaker:campplus | `iic/speech_campplus_sv_zh-cn_16k-common` | Apache-2.0 (FunASR)；CAM++ 权重为 ModelScope 模型许可，商用需确认 |
