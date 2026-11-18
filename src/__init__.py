"""面向课堂教学场景的录音自动分段与结构化标注系统。

模块分层（对应 PLAN 第 4.1 节）：

    preprocess  M1 解码 / 重采样 / 响度归一化 / 静音裁边
    segment     M2 端点检测与自适应分块
    speaker     M3 声纹嵌入、分层聚类、RTTM 读写
    asr         M4 识别封装与时间戳回填
    enhance     改进点 C 的按需门控增强前端
    metrics     M5 结构化教学指标
    evaluate    评测指标（DER / CER / cpCER / 边界 F1）
    app         M6 Gradio 呈现层
"""

__version__ = "0.1.0"
