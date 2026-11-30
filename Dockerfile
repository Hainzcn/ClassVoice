# 课声课堂语音分析工作台 —— 两个构建目标
#   web  : 浏览历史结果、人工复核、导出（不装 torch，实测 1.31 GB）
#   gpu  : web + torch cu124 + FunASR/Transformers，可跑真实推理（约 6 GB）
#
# 模型权重（约 8.1 GiB）不写入镜像，运行时挂载到 /app/models，见 docker-compose.yml。
# 构建：docker build -t classvoice:web --target web .
#       docker build -t classvoice:gpu --target gpu .
#
# 刻意不写 `# syntax=docker/dockerfile:1`：本文件未使用任何 BuildKit 专属语法，
# 去掉后少一次对 docker.io 的请求，境内网络不稳时不会卡在第一步。

# ---------- 1. 前端构建 ----------
FROM node:22-bookworm-slim AS webui
WORKDIR /ui
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# ---------- 2. 运行时公共层 ----------
FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    CSR_PROJECT_ROOT=/app \
    MODELSCOPE_CACHE=/app/models/modelscope \
    HF_HOME=/app/.cache/huggingface \
    HF_HUB_DISABLE_TELEMETRY=1

# ffmpeg/ffprobe：解码 mp3、m4a 等压缩音频；libgomp1：torch、pandas 的 OpenMP 运行时
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg libgomp1 curl tini \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# 默认走清华源：国内直连 pypi.org 容易在 TLS 阶段断流，海外可用
# --build-arg PIP_INDEX_URL=https://pypi.org/simple 覆盖
ARG PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
COPY requirements-web.txt ./
RUN pip install --index-url "$PIP_INDEX_URL" --retries 5 --timeout 60 \
        -r requirements-web.txt

COPY src ./src
COPY scripts ./scripts
COPY configs ./configs
COPY annot ./annot
COPY tests ./tests
COPY --from=webui /ui/dist ./frontend/dist

# outputs / reports / work / models / data 都由卷提供。镜像内只留空目录，
# 不挂载卷时也能启动（列表为空、无法新建推理），并保证 `docker build`
# 在全新 clone 上可用——录音与历史结果不进仓库，clone 后这些目录并不存在。
RUN mkdir -p /app/outputs /app/reports /app/work /app/models /app/data

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/api/health || exit 1

ENTRYPOINT ["tini", "--"]
CMD ["python", "scripts/launch_workbench.py", "--host", "0.0.0.0", "--no-browser"]

# ---------- 3. 只浏览网页 ----------
FROM base AS web
LABEL org.opencontainers.image.title="ClassVoice workbench (web)" \
      org.opencontainers.image.description="课堂语音分析工作台：浏览、复核、导出；不含推理依赖"

# ---------- 4. 真实推理（需 NVIDIA 驱动 + nvidia-container-toolkit） ----------
FROM base AS gpu
LABEL org.opencontainers.image.title="ClassVoice workbench (gpu)" \
      org.opencontainers.image.description="课堂语音分析工作台：含 CUDA 12.4 版 PyTorch 与推理依赖"

COPY requirements-inference.txt requirements-inference-verified.txt ./
# ARG 不跨 stage 继承，这里必须重新声明
ARG PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
# PyPI 的 Linux wheel 自带 CUDA 12.4 运行时（依赖 nvidia-*-cu12 系列），
# 不需要访问 download.pytorch.org；要用别的 CUDA 版本时用
# --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126 覆盖。
ARG TORCH_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
RUN pip install --index-url "$TORCH_INDEX_URL" --retries 5 --timeout 60 \
        torch==2.6.0 torchaudio==2.6.0 \
    && pip install --index-url "$PIP_INDEX_URL" --retries 5 --timeout 60 \
        -r requirements-inference-verified.txt
